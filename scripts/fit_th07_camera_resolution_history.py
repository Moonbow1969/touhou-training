"""Compare original camera resolution and history on identical TH07 TRAIN replay decisions."""

import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_movement_persistence import dump
from scripts.th07_retail_bank import direction
from scripts.th07_retail_fragment_intake import require, sha


SPECS = ((96, 1), (192, 1), (96, 4), (192, 4))
SEED = 21752200
UPDATES = 300
WIDTHS = (9, 2, 2, 2)


class ReplayVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.camera = nn.Sequential(
            nn.Conv2d(2, 32, 5, stride=3, padding=2), nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 5)), nn.Flatten(), nn.Linear(96*6*5, 192), nn.SiLU(),
        )
        self.history = nn.GRU(192, 192, batch_first=True)
        self.policy = nn.Linear(192, sum(WIDTHS))

    def forward(self, camera_history):
        batch, length = camera_history.shape[:2]
        cameras = self.camera(camera_history.flatten(0, 1)).reshape(batch, length, 192)
        sequence, _ = self.history(cameras)
        return self.policy(sequence[:, -1]).split(WIDTHS, dim=1)


def stage(root, row):
    path = root / row["path"]
    receipt = path / "source-audit.json"
    require(sha(receipt) == row["receipt_sha256"], "A qualified original dual camera receipt changed")
    audit = json.loads(receipt.read_bytes())
    count = audit["observed_camera_rows"]
    require(row["role"] == audit["role"] == "train" and row["stage"] == audit["source_stage"] == 1
            and row["author"] == audit["author"] and audit["admitted"]
            and count == audit["current_equal"] == audit["previous_equal"] == audit["cursor_equal"],
            "Only verified original TRAIN Stage 1 replays can be loaded")
    for name in ("training-labels.npz", "gray.raw.gz", "gray-192.raw.gz"):
        require(sha(path / name) == row["file_sha256"][name], f"Original dual camera artifact changed: {name}")
    with np.load(path / "training-labels.npz", allow_pickle=False) as data:
        camera_rows = data["five_native_frame_rows"]
        actual = data["action"]
        tick = data["native_tick"]
        words = data["stage_replay_words"]
        last = data["decision_row"]
        original_frame_ticks = data["all_camera_native_ticks"]
    require(len(actual) >= 1000 and actual.shape == (len(last), 4) and camera_rows.shape == (len(last), 5)
            and np.all(camera_rows[:, -1] == last) and np.all(np.diff(camera_rows, axis=1) == 1)
            and np.all((camera_rows >= 0) & (camera_rows < len(original_frame_ticks)))
            and np.array_equal(original_frame_ticks[last], tick) and np.all(np.diff(original_frame_ticks[camera_rows], axis=1) == 4)
            and np.all((tick >= 4) & (tick + 3 < len(words))),
            "Original five-camera windows or actions are invalid")
    observed = words[tick]
    bomb = np.diff(((words >> 1) & 1).astype(np.int8), prepend=0) > 0
    actions = np.column_stack((direction(observed), (observed >> 2) & 1, observed & 1, bomb[tick[:, None]+np.arange(4)].any(1)))
    require(np.array_equal(actual, actions), "Original replay action labels did not independently reproduce")
    change = actual[:, 0] != direction(words[tick-4])
    pixels = {width: np.frombuffer(gzip.decompress((path / name).read_bytes()), np.uint8).reshape(-1, height, width)
              for width, height, name in ((96, 112, "gray.raw.gz"), (192, 224, "gray-192.raw.gz"))}
    require(len(pixels[96]) == len(pixels[192]) and int(camera_rows.max()) < len(pixels[96]), "Paired original camera coverage differs")
    return dict(author=row["author"], indices=camera_rows, action=actual.astype(np.int64), change=change, pixels=pixels,
                orig_sha256=row["receipt_sha256"], camera_rows=len(pixels[96]), audit=audit)


def batch(row, select, width, history, device):
    indexes = row["indices"][select, -(history+1):]
    frames = row["pixels"][width][indexes]
    current = frames[:, 1:]
    delta = np.abs(current.astype(np.int16) - frames[:, :-1].astype(np.int16)).astype(np.uint8)
    camera = torch.from_numpy(np.stack((current, delta), axis=2)).to(device).float() / 255
    return camera, torch.from_numpy(row["action"][select]).to(device)


def fit(rows, width, history, device):
    torch.manual_seed(SEED)
    random = np.random.default_rng(SEED)
    network = ReplayVision().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=3e-4, weight_decay=.02)
    switches = [np.flatnonzero(row["change"]) for row in rows]
    require(all(len(positive) for positive in switches), "One original author has no actual switching labels")
    trace = []
    for step in range(1, UPDATES+1):
        latents, actions = [], []
        for author, positive in zip(rows, switches, strict=True):
            selection = np.r_[random.integers(len(author["action"]), size=8), random.choice(positive, size=4)]
            x, y = batch(author, selection, width, history, device)
            latents.append(x)
            actions.append(y)
        logits = network(torch.cat(latents))
        target = torch.cat(actions)
        losses = [F.cross_entropy(head, target[:, i]) for i, head in enumerate(logits)]
        loss = losses[0] + .25 * torch.stack(losses[1:]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            trace.append(dict(update=step, directional_ce=float(losses[0].detach()), combined_loss=float(loss.detach())))
    return network.eval(), trace


def evaluate(network, row, width, history, device):
    heads = [[] for _ in WIDTHS]
    with torch.inference_mode():
        for selected in np.array_split(np.arange(len(row["action"])), (len(row["action"])+31)//32):
            x, _ = batch(row, selected, width, history, device)
            for logits, storage in zip(network(x), heads, strict=True):
                storage.append(logits.cpu())
    targets = torch.from_numpy(row["action"])
    change = torch.from_numpy(row["change"])
    predictions = [torch.cat(part) for part in heads]
    movement = predictions[0]
    actual = targets[change, 0]
    counts = actual.bincount(minlength=9)
    success = actual[movement[change].argmax(1) == actual].bincount(minlength=9)
    ranks = counts > 0
    return dict(windows=len(change), actual_switches=int(change.sum()), switch_direction_nll=float(F.cross_entropy(movement[change], actual)),
                switch_direction_balanced_accuracy=float((success[ranks] / counts[ranks]).mean()),
                direction_nll=float(F.cross_entropy(movement, targets[:, 0])),
                per_head_nll=[float(F.cross_entropy(logits, targets[:, i])) for i, logits in enumerate(predictions)])


def run(root, roster_path, output):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    roster = json.loads(roster_path.read_bytes())
    require(roster["role"] == "train" and len(roster["rows"]) >= 4 and len({r["author"].casefold() for r in roster["rows"]}) == len(roster["rows"]),
            "Need four independently qualified TRAIN authors with signed original windows")
    rows = [stage(root, row) for row in roster["rows"]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(role="train", source_sha256=sha(roster_path), device=device, architectures="Identical Conv-GRU policy and parameter count for all arms",
                  design="Only crop resolution and contiguous observed window history vary. Each study uses the same 5-frame source rows and matched training sample indices.",
                  seed=SEED, updates_per_fit=UPDATES, groups=[dict(author=r["author"], cameras=r["camera_rows"], windows=len(r["action"])) for r in rows])
    dump(output / "protocol.json", report)
    print(json.dumps(report), flush=True)
    outcomes = {}
    for width, history in SPECS:
        key = f"{width}-pixels-{history}-states"
        outcomes[key] = {}
        for held in rows:
            network, log = fit([r for r in rows if r["author"] != held["author"]], width, history, device)
            scores = evaluate(network, held, width, history, device)
            outcomes[key][held["author"]] = dict(scores=scores, training_log=log)
            print(json.dumps(dict(arm=key, author=held["author"], **outcomes[key][held["author"]])), flush=True)
    dump(output / "report.json", dict(report, train_author_folds=outcomes, wall_seconds=time.monotonic()-start,
                                    statement="The evaluation measures prediction of authentic held-out TRAIN authors on their fixed replay images."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "roster", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.root, args.roster, args.output)
