"""Measure display differences between live and replay cameras from the same originals."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import zlib

import numpy as np

from scripts.th07_retail_fragment_intake import FRAME, require, sha


ORIGINS = ((21770621, "th07-ordinary-contact-train"), (21770622, "th07-ordinary-contact-train"),
           (21770626, "th07-ordinary-contact-expansion"))
OFFSETS = (-4, -3, -2, -1, 0, 1, 2)


def load(path):
    return json.loads(path.read_bytes())


def legacy_gray(rgb):
    rgb = rgb.astype(np.int32)
    gray = (19595 * rgb[:, :, 0] + 38470 * rgb[:, :, 1] + 7471 * rgb[:, :, 2] + 32768) >> 16
    four = gray.reshape(112, 4, 96, 4)
    return ((((four.sum(3) + 2) // 4).sum(1) + 2) // 4).astype(np.uint8)


def original(study, src, seed):
    live = study / src / "raw" / f"{seed}-parent"
    displayed = study / f"th07-true-color-contact-replay-{seed}-qualified"
    registration = load(displayed / "registration.json")
    verified = load(displayed / "verified.json")
    custody = load(displayed / "source-custody.json")
    display = displayed / "source.tar.gz"
    require(registration["seed"] == seed and registration["source_role"] == "train"
            and sha(live / "official-policy.rpy") == registration["replay_sha256"]
            and sha(displayed / "registration.json") == custody["registration_sha256"]
            and sha(display) == custody["source_sha256"] and verified["calibrated"], "Uncertified original display correspondence")
    with tarfile.open(display, "r:gz") as archive:
        payload = archive.extractfile("replay/rgb.z").read()
    require(hashlib.sha256(payload).hexdigest() == custody["members"]["replay/rgb.z"], "Replay pixels changed")
    gray = {}
    for row in load(displayed / "frame-index.json"):
        if not row["valid"]:
            continue
        low = row["offset"]
        pixels = zlib.decompress(payload[low:low + row["length"]])
        require(hashlib.sha256(pixels).hexdigest() == row["sha256"] and row["tick"] not in gray,
                "Replay frame content or native clock changed")
        gray[row["tick"]] = legacy_gray(np.frombuffer(pixels, np.uint8).reshape(448, 384, 3))
    trace = live / "policy-trace.npz"
    transfer = load(live / "source-transfer.json")
    require(sha(trace) == transfer["member_sha256"]["policy-trace.npz"], "Original frozen-controller pixels changed")
    results = []
    with np.load(trace, allow_pickle=False) as data:
        for t, frame in zip(data["native_tick"], data["frames"], strict=True):
            tick = int(t)
            require(frame.shape == FRAME, "Invalid original frame geometry")
            if all(tick + d in gray for d in OFFSETS):
                errors = [float(np.abs(gray[tick + d].astype(np.int16) - frame).mean()) for d in OFFSETS]
                results.append(dict(tick=tick, mae_by_offset=errors, tied_best_offsets=[d for d, e in zip(OFFSETS, errors) if e == min(errors)]))
    return dict(seed=seed, exact_rgb_packet_custody=sha(display), original_decision_frame_sha256=sha(trace), examples=results)


def run(study, out):
    items = [original(study, directory, seed) for seed, directory in ORIGINS]
    rows = [e for item in items for e in item["examples"]]
    errors = np.asarray([e["mae_by_offset"] for e in rows])
    combined = dict(originals=items, comparison_only="Same original trajectories, code phases and inputs. Pixels can have different actual "
                                                     "presentation ages. Offsets are a retrospective comparison, not actor features.",
                    pairs=len(rows), offsets=OFFSETS, average_mae=errors.mean(0).tolist(),
                    exact_by_offset=(errors == 0).sum(0).tolist(),
                    any_exact=sum(min(e["mae_by_offset"]) == 0 for e in rows),
                    unique_best={int(d): sum(e["tied_best_offsets"] == [d] for e in rows) for d in OFFSETS})
    with out.open("x", encoding="utf-8") as fh:
        json.dump(combined, fh, indent=2)
        fh.write("\n")
    print(json.dumps({k: v for k, v in combined.items() if k != "originals"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "out"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
