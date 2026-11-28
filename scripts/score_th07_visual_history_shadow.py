"""Run two learned visual histories on the exact same original camera streams."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.th07_retail_fragment_intake import camera_rows, require, sha, table
from scripts.th08_camera_history import reconstruct


LAGS = (4, 12, 24)


def load(path):
    return json.loads(path.read_bytes())


def probability_score(parent, wide, images, stage, tick, device):
    index = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(stage, tick, strict=True))}
    predecessor = [[index.get((int(s), int(t) - d), -1) for d in LAGS] for s, t in zip(stage, tick, strict=True)]
    predecessor = torch.tensor(predecessor, dtype=torch.long)
    require(len(index) == len(stage) and (predecessor < torch.arange(len(images))[:, None]).all(), "Ambiguous original visual history")
    left, right, tokens = [], [], []
    with torch.inference_mode():
        for block in torch.from_numpy(images).split(64):
            x = block.to(device).float() / 255.
            a = parent(x, torch.zeros(len(x), 3, 128, device=device), torch.zeros(len(x), 3, dtype=torch.bool, device=device))
            left.append(tuple(v.cpu().clone() for v in a[:5]))
            tokens.append(a[5].cpu().clone())
        tokens = torch.cat(tokens).to(device)
        for pos in torch.arange(len(images)).split(64):
            x = torch.from_numpy(images)[pos].to(device).float() / 255.
            at = predecessor[pos].to(device)
            b = wide(x, tokens[at.clamp_min(0)], at >= 0)
            right.append(tuple(v.cpu().clone() for v in b[:5]))
    sides = [tuple(torch.cat(part) for part in zip(*side, strict=True)) for side in (left, right)]
    require(all(torch.equal(a, b) for a, b in zip(*[v[2:] for v in sides], strict=True)), "Temporal study changed an excluded original head")
    sides = [[h.softmax(1).numpy() for h in v[:2]] for v in sides]
    return sides, predecessor.numpy()


def run(study, fit, output, device):
    torch.set_num_threads(2)
    report_path = fit / "report.json"
    fitted = load(report_path)
    arms = ("current", "wide")
    paths = [fit / fitted["shadow_actors"][arm]["file"] for arm in arms]
    require(all(sha(path) == fitted["shadow_actors"][name]["sha256"] for path, name in zip(paths, arms, strict=True)),
            "Shadow actor changed after the learned comparison")
    actors = [torch.jit.load(str(path), map_location=device).eval() for path in paths]
    registration = study / "protocol.json"
    plan = load(registration)
    summaries = []
    for lane in plan["lanes"]:
        folder = study / "raw" / f"{lane['seed']}-{lane['arm']}"
        transfer = load(folder / "source-transfer.json")
        require(transfer["protocol_sha256"] == sha(registration) and lane["role"] == "train"
                and all(sha(folder / name) == digest for name, digest in transfer["member_sha256"].items()),
                "Shadow original source changed")
        native, controls, applied = (table(folder / name) for name in ("native-input.csv", "controls.csv", "applied.csv"))
        with np.load(folder / "policy-trace.npz", allow_pickle=False) as raw:
            states = camera_rows(native, controls, applied, raw)
            camera = raw["frames"]
        pairs = reconstruct(camera, 0, len(camera), 1)
        probability, prior = probability_score(*actors, pairs, states["stage"], states["tick"], device)
        (current_move, current_focus), (wide_move, wide_focus) = probability
        query = (states["stage"] == 1) & (prior >= 0).all(1)
        tv = np.column_stack([np.abs(a - b).sum(1) * .5 for a, b in zip(*probability, strict=True)])
        result = {}
        for label, test in (("all", query), ("early", query & (states["tick"] < 2000)), ("late", query & (states["tick"] >= 4000))):
            at = np.flatnonzero(test)
            if not len(at):
                continue
            moves = [float((1. - (p[at] * p[prior[at, 0]]).sum(1)).mean()) for p in (current_move, wide_move)]
            result[label] = dict(rows=len(at), tv=tv[at].mean(0).tolist(), expected_open_loop_movement_switch=moves,
                                 focus=[float(x[at, 1].mean()) for x in (current_focus, wide_focus)])
        summaries.append(dict(seed=lane["seed"], source_sha256=sha(folder / "source-transfer.json"), scopes=result))
    record = dict(role="original label-free camera shadow only", actors=dict(zip(arms, map(sha, paths), strict=True)),
                  training_report_sha256=sha(report_path), original_scope_sha256=sha(registration), rows=summaries,
                  legacy_shoot_bomb_value_bit_identical=True)
    with output.open("x", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
        fh.write("\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "fit", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(**vars(cli.parse_args()))
