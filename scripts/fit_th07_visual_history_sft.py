"""Compare exact human replay image histories at matched actor size."""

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


SEED = 21772020
UPDATES = 350
BATCH = 192
HISTORY = {"current": (0, 0, 0, 0), "recent": (0, 4, 8, 12), "wide": (0, 4, 12, 24)}


def load(path):
    return json.loads(path.read_bytes())


class HistoryResidual(nn.Module):
    def __init__(self, move_focus=False):
        super().__init__()
        self.embedding = nn.Linear(128, 64)
        self.slot = nn.Parameter(torch.zeros(4, 64))
        self.temporal = nn.MultiheadAttention(64, 4, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, sum(HEADS)))
        allowed = [1.] * sum(HEADS)
        if move_focus:
            allowed[sum(HEADS[:2]):] = [0.] * sum(HEADS[2:])
        self.register_buffer("allowed", torch.tensor(allowed))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, tokens):
        x = self.embedding(tokens) + self.slot
        attended, _ = self.temporal(x[:, :1], x, x, need_weights=False)
        return self.readout(x[:, 0] + attended[:, 0]) * self.allowed


class CameraHistoryPolicy(nn.Module):
    """Infer from one current camera and already-computed past-camera features."""

    def __init__(self, parent, residual, use_past):
        super().__init__()
        self.parent = parent
        self.residual = residual
        self.use_past = use_past

    def forward(self, camera, past, present):
        current = hidden(self.parent, camera)
        before = current[:, None].expand(-1, 3, -1)
        if self.use_past:
            before = torch.where(present[:, :, None], past, before)
        logits = self.residual(torch.cat((current[:, None], before), 1)).split(HEADS, 1)
        base = self.parent(camera)
        return base[0] + logits[0], base[1] + logits[1], base[2], base[3], base[4], current


def verified_reader(human, row, registration):
    folder = human / row["native_path"]
    proof = folder / "source-audit.json"
    require(sha(proof) == row["source_audit_sha256"], "Original human replay proof changed")
    outcome = load(proof)
    require(outcome["role"] == row["role"] == "train" and outcome["admitted"] and outcome["protocol_sha256"] == registration,
            "A non-TRAIN origin was offered for SFT")
    camera, labels = (folder / row[k] for k in ("low_file", "labels_file"))
    require(sha(camera) == row["low_sha256"] and sha(labels) == row["labels_sha256"], "Original replay evidence changed")
    pixels = np.frombuffer(gzip.decompress(camera.read_bytes()), np.uint8).reshape(-1, *FRAME)
    with np.load(labels, allow_pickle=False) as artifact:
        t = artifact["all_camera_native_ticks"]
        decision = artifact["native_tick"]
        action = artifact["action"]
        require(np.array_equal(t[artifact["decision_row"]], decision) and len(t) == len(pixels),
                "Original human pixels do not match action labels")
    return pixels, t, decision, action


def intake(human, row, registration, parent, device):
    pixels, t, decisions, actions = verified_reader(human, row, registration)
    clock = {int(when): i for i, when in enumerate(t)}
    require(len(clock) == len(t) and (np.diff(t) > 0).all(), "Human replay camera clocks repeat")
    suffix = {delta for times in HISTORY.values() for delta in times}
    required = suffix | {delta + 4 for delta in suffix}
    accept = np.asarray([all(int(when) - shift in clock for shift in required) for when in decisions])
    selected = decisions[accept]
    current = np.asarray([clock[int(tick) - lag] for tick in selected for lag in sorted(suffix)]).reshape(len(selected), -1)
    unique = np.unique(current)
    predecessor = [clock[int(t[i]) - 4] for i in unique]
    difference = np.abs(pixels[unique].astype(np.int16) - pixels[predecessor]).astype(np.uint8)
    x = torch.from_numpy(np.stack((pixels[unique], difference), axis=1))
    features, base = [], []
    with torch.inference_mode():
        for block in x.split(96):
            image = block.to(device).float() / 255
            features.append(hidden(parent, image).cpu())
            base.append(torch.cat(parent(image)[:4], 1).cpu())
    features, base = [torch.cat(seq).clone() for seq in (features, base)]
    decoded = np.searchsorted(unique, current)
    offsets = {x: i for i, x in enumerate(sorted(suffix))}
    return dict(author=row["author"], t=selected, action=torch.from_numpy(actions[accept]).long(), base=base[decoded[:, 0]],
                by_arm={k: features[decoded[:, [offsets[lag] for lag in delays]]] for k, delays in HISTORY.items()},
                source_audit_sha256=row["source_audit_sha256"], omitted=int((~accept).sum()))


def dataset(rows, arm, device):
    values = [torch.cat([source["by_arm"][arm] for source in rows]).to(device)]
    values.extend(torch.cat([source[k] for source in rows]).to(device) for k in ("base", "action"))
    return values


def fit(rows, arm, device, move_focus):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = HistoryResidual(move_focus=move_focus).to(device)
    x, base, action = dataset(rows, arm, device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0007)
    curve = []
    for i in range(UPDATES):
        j = torch.randint(len(x), (BATCH,), generator=rng).to(device)
        logits = (base[j] + model(x[j])).split(HEADS, 1)
        train_heads = logits[:2] if move_focus else logits
        loss = sum(F.cross_entropy(h, action[j, k]) for k, h in enumerate(train_heads))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 50 == 0 or i == UPDATES - 1:
            curve.append(dict(step=i + 1, loss=float(loss.detach())))
    return model.eval(), curve


def score(row, model, arm, device):
    x, base, action = dataset([row], arm, device)
    with torch.inference_mode():
        logits = (base + model(x)).split(HEADS, 1)
        loss = torch.stack([F.cross_entropy(h, action[:, i], reduction="none") for i, h in enumerate(logits)], 1).cpu().numpy()
    scopes = {"all": np.ones(len(loss), dtype=bool), "late": row["t"] >= 4000}
    return {k: dict(n=int(use.sum()), head_nll=loss[use].mean(0).tolist()) for k, use in scopes.items() if use.any()}


def run(human, parent, output, device, move_focus):
    torch.set_num_threads(2)
    started = time.monotonic()
    registration, plan = human / "protocol.json", human / "qualified-train.json"
    recorded = load(plan)
    require(sha(parent) == PARENT and recorded["protocol_sha256"] == sha(registration)
            and len(recorded["rows"]) == recorded["sealed"] == 8, "Registered normal TRAIN author roster changed")
    source = torch.jit.load(str(parent), map_location=device).eval()
    rows = [intake(human, row, sha(registration), source, device) for row in recorded["rows"]]
    output.mkdir(exist_ok=False)
    folds = []
    for i, row in enumerate(rows):
        train = rows[:i] + rows[i+1:]
        report = dict(author=row["author"], source_sha256=row["source_audit_sha256"], omitted=row["omitted"], arms={})
        for arm in HISTORY:
            trained, curve = fit(train, arm, device, move_focus)
            report["arms"][arm] = dict(metrics=score(row, trained, arm, device), curve=curve)
        folds.append(report)
        print(json.dumps(report), flush=True)
    results = {scope: {arm: np.asarray([r["arms"][arm]["metrics"][scope]["head_nll"] for r in folds
                                        if scope in r["arms"][arm]["metrics"]]).mean(0).tolist()
                       for arm in HISTORY} for scope in ("all", "late")}
    data = dict(role="actual human Stage 1 imitation, offline only", history_native_tick_lags=HISTORY,
                independent_authors=len(rows), exact_matched_rows=sum(len(r["t"]) for r in rows),
                data_sha256=sha(plan), parent_sha256=sha(parent), same_size_parameters=sum(p.numel() for p in HistoryResidual().parameters()),
                whole_origin_folds=folds, macro_nll=results, optimizer_steps=UPDATES,
                fit_heads=["movement", "focus"] if move_focus else ["movement", "focus", "shoot", "bomb"])
    if move_focus:
        parent_cpu = torch.jit.load(str(parent), map_location="cpu").eval()
        fixed = (torch.rand(1, 2, *FRAME), torch.zeros(1, 3, 128), torch.ones(1, 3, dtype=torch.bool))
        data["shadow_actors"] = {}
        for arm in ("current", "wide"):
            model, curve = fit(rows, arm, device, True)
            native = CameraHistoryPolicy(parent_cpu, model.cpu(), arm == "wide").eval()
            actual = output / f"{arm}.ts"
            with torch.inference_mode():
                torch.jit.trace(native, fixed).save(str(actual))
                result = torch.jit.load(str(actual))(*fixed)
                legacy = parent_cpu(fixed[0])
                require(all(torch.equal(a, b) for a, b in zip(result[2:5], legacy[2:5], strict=True)),
                        "Only Movement and Focus may change in the temporal policy")
            data["shadow_actors"][arm] = dict(file=actual.name, sha256=sha(actual), training_curve=curve)
        data["actor_input_contract"] = ("Current original grayscale pair; [N,3,128] past visual tokens at the arm's "
                                        "fixed native ages; [N,3] bool past availability. Return four original "
                                        "action heads, original critic, and [N,128] derived current camera token.")
    data["wall_seconds"] = time.monotonic() - started
    (output / "report.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("human", "parent", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--move-focus", action="store_true")
    run(**vars(parser.parse_args()))
