"""Compare two Bomb costs on authentic ordinary cameras without driving a game."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np
import torch

from scripts.score_th07_ordinary_contact_training import qualified_ticks
from scripts.th07_retail_fragment_intake import camera_rows, require, sha, table
from scripts.th08_camera_history import reconstruct


SEEDS = tuple(range(21770633, 21770637))


def load(path):
    return json.loads(path.read_bytes())


def run(study, base, penalty, output, device):
    torch.set_num_threads(2)
    actor = [torch.jit.load(str(path), map_location=device).eval() for path in (base, penalty)]
    registration = study / "protocol.json"
    lanes = load(registration)["lanes"]
    require(sorted(e["seed"] for e in lanes) == list(SEEDS), "Unexpected independent original shadow roster")
    rows = []
    for lane in lanes:
        folder = study / "raw" / f"{lane['seed']}-parent"
        transfer_path = folder / "source-transfer.json"
        transfer = load(transfer_path)
        require(transfer["protocol_sha256"] == sha(registration) and transfer["seed"] == lane["seed"]
                and all(sha(folder / name) == digest for name, digest in transfer["member_sha256"].items()),
                "Original action/camera source changed")
        sidecar = folder / "contact-observer"
        bound = load(sidecar / "sidecar-transfer.json")
        require(all(sha(sidecar / name) == digest for name, digest in bound.items()), "Original contact archive changed")
        native, controls, applied = (table(folder / name) for name in ("native-input.csv", "controls.csv", "applied.csv"))
        slots = list(struct.iter_unpack("<HH", (folder / "record-stage1.bin").read_bytes()[44:]))
        clock, _, _ = qualified_ticks(sidecar / "original-contact.csv", slots)
        with np.load(folder / "policy-trace.npz", allow_pickle=False) as source:
            state = camera_rows(native, controls, applied, source)
            camera = source["frames"]
        stocked = np.asarray([clock.get(int(r["tick"]), {}).get("state", -1) == 0 and r["bombs"] > 0 for r in state])
        x = torch.from_numpy(reconstruct(camera, 0, len(camera), 1)[stocked])
        sums = np.zeros(2)
        with torch.inference_mode():
            for batch in x.split(64):
                inputs = batch.to(device).float() / 255.
                a, b = [m(inputs) for m in actor]
                require(all(torch.equal(a[j], b[j]) for j in (0, 1, 2, 4)), "The cost study changed a non-Bomb head")
                sums += [float(y[3].softmax(1)[:, 1].double().sum()) for y in (a, b)]
        rows.append(dict(seed=lane["seed"], decisions=len(x), p_bomb=(sums / len(x)).tolist(),
                         same_non_bomb_logits=True, source_sha256=sha(transfer_path)))
    total = sum(e["decisions"] for e in rows)
    pooled = sum(np.asarray(e["p_bomb"]) * e["decisions"] for e in rows) / total
    report = dict(scope="Independent original shadow: native controllable state and positive Bomb stock, no actors "
                  "used for actual game input", matched_decisions=total, original_credits=rows,
                  base_sha256=sha(base), cost_sha256=sha(penalty), p_bomb=pooled.tolist(),
                  percentage_point_change=100 * float(pooled[1] - pooled[0]))
    with output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "base", "penalty", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(**vars(p.parse_args()))
