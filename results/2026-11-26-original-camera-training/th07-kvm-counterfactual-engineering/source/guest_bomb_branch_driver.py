"""Collect two identical native continuations from a planned guest branch barrier."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time


PLANNED_DECISION = 128
NEXT_DECISIONS = 120


def read_exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise RuntimeError(f"Original stream incomplete: {len(data)}/{count}")
    return data


def run(wine, capture, original_prefix, bomb_pilot=False, anchor_override=None):
    if not wine.is_absolute() or not capture.is_absolute() or os.geteuid() != 0:
        raise ValueError("Run only inside the private original Linux VM with explicit mounts")
    masks = json.loads(original_prefix.read_bytes())
    anchor = anchor_override if anchor_override is not None else 64 if bomb_pilot else PLANNED_DECISION
    n = anchor + NEXT_DECISIONS
    if len(masks) < n or any(mask & ~247 for mask in masks[:n]):
        raise ValueError("Expected immutable native masks from the signed train-only prefix")
    proof = capture / "branch-original-ledger.ndjson"
    packet = capture / "branch-anchor-camera.bin"
    gate = capture / "branch-choice.txt"
    with (capture / "branch-actor.err").open("xb") as err, \
            (capture / "branch-original-gray.bin").open("xb", buffering=0) as frames, \
            proof.open("x", buffering=1) as ledger:
        proc = subprocess.Popen(["chroot", str(wine), "/usr/bin/env", "HOME=/root", "DISPLAY=:73", "/branch-actor",
                                 "2", str(n), str(anchor)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
        (capture / "branch-controller-ready").touch()
        try:
            while True:
                kind, sequence, tick, key, lives, bombs, ns = struct.unpack("<6IQ", read_exact(proc.stdout, 32))
                state = dict(kind=kind, sequence=sequence, native_tick=tick, native_word=key, spares=lives, bombs=bombs, camera_ns=ns)
                if kind in (2, 5):
                    print(json.dumps(state), file=ledger)
                    break
                image = read_exact(proc.stdout, 112 * 96)
                state["camera_sha256"] = hashlib.sha256(image).hexdigest()
                frames.write(image)
                if kind == 4:
                    print(json.dumps(state), file=ledger)
                    break
                if kind != 1 or sequence >= n:
                    raise RuntimeError("Unexpected original action scope")
                wanted = masks[sequence]
                if sequence == anchor:
                    packet.write_bytes(image)
                    (capture / "branch-anchor-frame.json").write_text(json.dumps(state) + "\n", encoding="utf-8")
                    until = time.monotonic() + 26
                    while not gate.exists():
                        if time.monotonic() >= until:
                            raise TimeoutError("The private branch release was not provided")
                        time.sleep(.01)
                    choice = gate.read_text(encoding="ascii").strip()
                    if bomb_pilot:
                        if choice not in ("cast", "hold") or bombs < 1:
                            raise ValueError("The pilot needs a verified stocked original and a registered intervention")
                        wanted = wanted | 2 if choice == "cast" else wanted & ~2
                        state["pilot_choice"] = choice
                    elif choice != "same":
                        raise ValueError("The identical-control qualification uses only the same mask")
                state["requested"] = wanted
                print(json.dumps(state), file=ledger)
                proc.stdin.write(struct.pack("<I", wanted))
                proc.stdin.flush()
        finally:
            proc.stdin.close()
            status = proc.wait(timeout=20)
            (capture / "branch-worker-exit.txt").write_text(str(status) + "\n", encoding="ascii")
            if status:
                raise RuntimeError(f"Original recorder exited {status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wine", "capture", "original_prefix"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--bomb-pilot", action="store_true")
    parser.add_argument("--anchor-index", type=int, choices=(64, 92))
    args = parser.parse_args()
    run(args.wine, args.capture, args.original_prefix, args.bomb_pilot, args.anchor_index)
