"""Test whether exact on-camera player position helps imitate independent human replays."""

import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_stage1_movement_head import hidden
from scripts.th07_retail_fragment_intake import FRAME, HEADS, PARENT, require, sha


SEED = 21771970
UPDATES, BATCH = 300, 160
ARMS = ("camera", "oracle_xy", "shuffled_xy")


def load(path):
    return json.loads(path.read_bytes())


def read_original(root, row, actor, device, protocol):
    case = root / row["native_path"]
    proof = case / "source-audit.json"
    require(row["role"] == "train" and sha(proof) == row["source_audit_sha256"], "Unregistered author or changed witness")
    witness = load(proof)
    require(witness["admitted"] and witness["role"] == "train" and witness["source_stage"] == 1
            and witness["author"] == row["author"] and witness["protocol_sha256"] == protocol,
            "Human original replay identity changed")
    gray, labels = (case / row[k] for k in ("low_file", "labels_file"))
    require(sha(gray) == row["low_sha256"] and sha(labels) == row["labels_sha256"], "Original human replay pixels changed")
    pixels = np.frombuffer(gzip.decompress(gray.read_bytes()), dtype=np.uint8).reshape(-1, *FRAME)
    with np.load(labels, allow_pickle=False) as tape:
        indices = tape["decision_row"]
        ticks = tape["native_tick"]
        original = tape["all_camera_native_ticks"]
        action = tape["action"]
        coords = tape["xy_at_camera_native"]
    require(len(pixels) == len(original) and np.array_equal(original[indices], ticks)
            and action.shape == (len(ticks), 4) and np.isfinite(coords).all(), "Camera and physical human action clocks differ")
    prev = np.searchsorted(original, ticks - 4)
    eligible = (prev < len(original)) & (original[np.minimum(prev, len(original) - 1)] == ticks - 4)
    now, earlier = pixels[indices[eligible]], pixels[prev[eligible]]
    difference = np.abs(now.astype(np.int16) - earlier).astype(np.uint8)
    paired = torch.from_numpy(np.stack((now, difference), axis=1))
    features, old = [], []
    with torch.inference_mode():
        for batch in paired.split(100):
            x = batch.to(device).float() / 255.
            features.append(hidden(actor, x).cpu())
            old.append(torch.cat(actor(x)[:4], 1).cpu())
    x, targets, xy = torch.cat(features).clone(), torch.from_numpy(action[eligible]).long(), coords[eligible]
    times = ticks[eligible]
    scale = torch.tensor((384., 448.))
    position = torch.from_numpy(xy) / scale - .5
    control = position.clone()
    rng = np.random.default_rng(SEED + row["source_id"])
    for bucket in np.unique(times // 256):
        at = np.flatnonzero(times // 256 == bucket)
        control[at] = position[rng.permutation(at)]
    return dict(author=row["author"], source_id=row["source_id"], x=x, old=torch.cat(old).clone(), target=targets,
                native_ticks=times, modalities={"camera": torch.zeros_like(position), "oracle_xy": position, "shuffled_xy": control},
                proof=dict(source_id=row["source_id"], name=row["author"], physical_rows=len(x), labels_sha256=sha(labels),
                           original_sha256=witness["source_sha256"], camera_sha256=sha(gray),
                           omitted_missing_t_minus4=int((~eligible).sum())))


def arrays(rows, arm, device):
    return [torch.cat([r[k] for r in rows]).to(device) for k in ("x", "old", "target")] + [
        torch.cat([r["modalities"][arm] for r in rows]).to(device)]


def fit(rows, arm, device):
    x, old, y, position = arrays(rows, arm, device)
    torch.manual_seed(SEED)
    layer = nn.Sequential(nn.Linear(x.shape[1] + 2, 64), nn.SiLU(), nn.Linear(64, sum(HEADS))).to(device)
    nn.init.zeros_(layer[-1].weight)
    nn.init.zeros_(layer[-1].bias)
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(layer.parameters(), lr=.0008)
    history = []
    for i in range(UPDATES):
        j = torch.randint(len(x), (BATCH,), generator=rng).to(device)
        q = old[j] + layer(torch.cat((x[j], position[j]), 1))
        loss = sum(F.cross_entropy(logit, y[j, k]) for k, logit in enumerate(q.split(HEADS, 1)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if not i % 50 or i == UPDATES - 1:
            history.append(dict(step=i + 1, loss=float(loss.detach())))
    return layer.eval(), history


def test(model, row, arm, device):
    x, old, y, position = arrays([row], arm, device)
    with torch.inference_mode():
        logits = (old + model(torch.cat((x, position), 1))).split(HEADS, 1)
        loss = torch.stack([F.cross_entropy(h, y[:, i], reduction="none") for i, h in enumerate(logits)], 1).cpu().numpy()
        accuracy = torch.stack([h.argmax(1) == y[:, i] for i, h in enumerate(logits)], 1).cpu().numpy()
    slices = {"all": np.ones(len(loss), dtype=bool), "late": row["native_ticks"] >= 4000}
    return {key: dict(n=int(use.sum()), nll=loss[use].mean(0).tolist(), accuracy=accuracy[use].mean(0).tolist())
            for key, use in slices.items() if use.any()}


def run(human, parent, output, device):
    torch.set_num_threads(2)
    start = time.monotonic()
    require(sha(parent) == PARENT, "Frozen original actor changed")
    input_plan, qualified = human / "protocol.json", human / "qualified-train.json"
    sources = load(qualified)
    require(sources["role"] == "train" and sources["sealed"] == 8 and sources["protocol_sha256"] == sha(input_plan),
            "Expected eight verified independent TRAIN authors")
    actor = torch.jit.load(str(parent), map_location=device).eval()
    rows = [read_original(human, row, actor, device, sha(input_plan)) for row in sources["rows"]]
    output.mkdir(exist_ok=False)
    report = dict(role="offline supervised diagnostic", actual_authors=len(rows), original_camera_label_pairs=sum(len(r["x"]) for r in rows),
                  signed_human_data_sha256=sha(qualified), parent_sha256=PARENT, arms=ARMS, epochs="300 matched gradient updates",
                  position_usage="Measured native XY is used for the training and diagnostic oracle input only. "
                                 "The shuffled controls preserve the 256-tick band and replay author.",
                  sources=[row["proof"] for row in rows], folds=[])
    for i, row in enumerate(rows):
        train = rows[:i] + rows[i + 1:]
        fold = dict(author=row["author"], results={}, step_losses={})
        for arm in ARMS:
            fitted, stats = fit(train, arm, device)
            fold["results"][arm] = test(fitted, row, arm, device)
            fold["step_losses"][arm] = stats
        report["folds"].append(fold)
        print(json.dumps(fold), flush=True)
    report["equal_author_nll"] = {
        key: {arm: np.asarray([e["results"][arm][key]["nll"] for e in report["folds"] if key in e["results"][arm]]).mean(0).tolist()
              for arm in ARMS} for key in ("all", "late")}
    report["wall_seconds"] = time.monotonic() - start
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["equal_author_nll"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "parent", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(**vars(cli.parse_args()))
