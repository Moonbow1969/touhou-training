"""Measure whether recorded original-render deltas can change the frozen actor."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.th07_retail_fragment_intake import PARENT, require, sha


def camera(folder):
    rows = [json.loads(line) for line in (folder / "decisions.ndjson").read_bytes().splitlines()]
    raw = np.memmap(folder / "cameras.bin", dtype=np.uint8, mode="r").reshape(-1, 46272)
    ticks = np.asarray([int(row["tick"]) for row in rows])
    require(len(raw) == len(ticks), "Original camera packets returned at a different count")
    return ticks, raw[:, 0:10752].reshape(-1, 112, 96), raw[:, 13824:46080].reshape(-1, 3, 112, 96)


def predict(model, gray, earlier, rows):
    current = gray[rows].astype(np.float32) / 255.0
    history = np.abs(current - earlier[rows].astype(np.float32) / 255.0)
    with torch.inference_mode():
        scores = model(torch.from_numpy(np.stack((current, history), axis=1)))
        return [h.softmax(dim=-1).numpy() for h in scores[:4]]


def pair(root, left, right, model):
    ticks, a, rgb_a = camera(root / left)
    other, b, rgb_b = camera(root / right)
    require(np.array_equal(ticks, other), "Original and replay visual decisions are not tick matched")
    colors = (rgb_a != rgb_b).any(axis=1)
    changed = colors.any(axis=(1, 2))
    a_before, b_before = np.roll(a, 1, axis=0), np.roll(b, 1, axis=0)
    if left.startswith("A-") and right.startswith("B-"):
        for name, frames in (("live", a_before), ("reconstruct", b_before)):
            frames[0] = np.fromfile(root / name / "prior-gray-at-pivot.bin", dtype="u1").reshape(112, 96)
    else:
        a_before[0], b_before[0] = a[0], b[0]
    relevant = np.flatnonzero((a != b).any(axis=(1, 2)) | (a_before != b_before).any(axis=(1, 2)))
    result = {
        "compared_rgb_frames": len(ticks),
        "native_ticks_with_different_rgb": ticks[changed].tolist(),
        "rgb_deltas": [
            {"tick": int(ticks[i]), "changed_pixels": int(colors[i].sum()),
             "rgb_MAE_out_of_255": float(np.abs(rgb_a[i].astype("i2") - rgb_b[i]).mean()),
             "rgb_max_channel_delta": int(np.abs(rgb_a[i].astype("i2") - rgb_b[i]).max()),
             "exact_match_to_replay_neighbor": [int(ticks[j]) for j in range(max(0, i - 1), min(len(ticks), i + 2))
                                                if j != i and np.array_equal(rgb_a[i], rgb_b[j])]}
            for i in np.flatnonzero(changed)
        ],
        "actor_input_different_ticks": ticks[relevant].tolist(),
        "actor_result": [],
    }
    if len(relevant):
        ah, bh = predict(model, a, a_before, relevant), predict(model, b, b_before, relevant)
        gap = np.stack([np.abs(x - y).sum(axis=1) / 2 for x, y in zip(ah, bh, strict=True)], axis=1)
        flipped = np.stack([x.argmax(axis=1) != y.argmax(axis=1) for x, y in zip(ah, bh, strict=True)], axis=1)
        result["actor_result"] = [{"tick": int(ticks[i]), "total_variation": gap[j].tolist(),
                                  "greedy_action_changed": flipped[j].tolist()}
                                 for j, i in enumerate(relevant)]
    return result


def main(engineering, policy, output):
    root = engineering / "source"
    signed = json.loads((engineering / "equivalence-audit.json").read_bytes())
    require(signed["prefix"]["native"]["qualified"] and sha(policy) == PARENT,
            "Physical premise or frozen actor changed")
    torch.set_num_threads(1)
    model = torch.jit.load(str(policy), map_location="cpu").eval()
    result = {"scope": "retrospective engineering diagnostic using only a single original prefix and five paired arms",
              "frozen_policy_sha256": sha(policy), "source_audit_sha256": sha(engineering / "equivalence-audit.json"),
              "heads": ["movement", "focus", "shot", "bomb"],
              "measure": "Total variation compares the actual distribution on each head, independent of random samples.",
              "opening": pair(root, "live", "reconstruct", model),
              "continuations": {arm: pair(root, f"A-{arm}", f"B-{arm}", model) for arm in signed["pairs"]}}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("engineering", "policy", "output"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
