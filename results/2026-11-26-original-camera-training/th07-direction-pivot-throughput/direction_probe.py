"""Collect a bounded nine-direction pilot from a frozen original TH07 state."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import time

import numpy as np
import torch


SHAPE = (112, 96)
GRAY_BYTES = 112 * 96
PACKET = struct.Struct("<6IQ")
HOLD_BITS = [(16, 0, 32)[i // 3] | (64, 0, 128)[i % 3] for i in range(9)]


def exact(stream, size):
    value = stream.read(size)
    if len(value) != size:
        raise EOFError(f"Short original packet: {len(value)}/{size}")
    return value


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True)
        f.write("\n")


def run(arm):
    root = Path(__file__).resolve().parent
    vm = root.parent
    settings = json.loads((root / "protocol.json").read_bytes())
    path = root / "parent.ts"
    if digest(path) != settings["parent_sha256"]:
        raise ValueError("Original parent policy differs from the registration")
    torch.set_num_threads(1)
    model = torch.jit.load(str(path), map_location="cpu").eval()
    risk = None
    if "risk_model_sha256" in settings:
        risk_path = root / "risk.ts"
        if digest(risk_path) != settings["risk_model_sha256"]:
            raise ValueError("The frozen sampling risk model changed")
        risk = torch.jit.load(str(risk_path), map_location="cpu").eval()
    rng = torch.Generator().manual_seed(settings["seed"])
    output = root / arm
    output.mkdir(exist_ok=False)
    retrospective = settings.get("reference_miss_lookback")
    reuse_pivot = os.environ.get("TH07_BRANCH_REUSE_PIVOT") == "1"
    if (arm == "seek" or reuse_pivot) and not retrospective:
        raise ValueError("A graded original source is required before seeking its pivot")
    reference = None
    if retrospective and arm not in ("prefix", "source"):
        reference = {r["index"]: r for r in (json.loads(line) for line in (root / "source/decisions.ndjson").read_bytes().splitlines())}
    direction = 4 if arm == "repeat-neutral" else int(arm[1:]) if arm.startswith("d") else None
    previous, target = None, None
    if arm != "prefix":
        anchor = "pivot-" if reuse_pivot else ""
        target = json.loads((root / f"{anchor}selected.json").read_bytes())
        previous = torch.from_numpy(np.fromfile(root / f"{anchor}prior-gray.bin", dtype=np.uint8)).reshape(SHAPE).float() / 255
        rng.set_state(torch.from_numpy(np.fromfile(root / f"{anchor}presample-rng.bin", dtype=np.uint8)))
    command = ["ssh", "-T", "-p", "24407", "-i", str(vm / "management-key"), "-o",
               f"UserKnownHostsFile={vm / 'guest-known-hosts'}", "-o", "StrictHostKeyChecking=yes", "-o",
               "BatchMode=yes", "ubuntu@127.0.0.1", "sudo", "-n", "python3", "-u", "/tmp/direction-pilot-relay.py"]
    (output / "ready").touch()
    if os.environ.get("TH07_BRANCH_START_GATE") == "1":
        deadline = time.monotonic() + 70
        while not (output / "start").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("The original VM did not release the prewarmed host worker")
            time.sleep(.025)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as relay, \
            (output / "decisions.ndjson").open("x", buffering=1, encoding="utf-8") as trace, \
            (output / "original-gray-hud.bin").open("xb") as image_tape, torch.inference_mode():
        anchor_logits = None
        zero_stock_since = None
        pivot = json.loads((root / "reference-pivot.json").read_bytes()) if reference is not None else None
        while True:
            kind, index, tick, word, spares, bombs, ns = PACKET.unpack(exact(relay.stdout, PACKET.size))
            row = dict(kind=kind, index=index, tick=tick, word=word, spares=spares, bombs=bombs, camera_ns=ns)
            if kind in (1, 4):
                payload = exact(relay.stdout, GRAY_BYTES + 3072)
                image_tape.write(payload)
                row["camera_sha256"] = sha256(payload).hexdigest()
            if kind != 1:
                print(json.dumps(row), file=trace)
                break
            current = torch.from_numpy(np.frombuffer(payload[:GRAY_BYTES], dtype=np.uint8).copy()).reshape(SHAPE).float() / 255
            if previous is None:
                previous = current
            field = torch.stack((current, (current - previous).abs()))[None]
            if bombs > 0:
                zero_stock_since = None
            elif zero_stock_since is None:
                zero_stock_since = tick
            eligible = arm == "prefix" and tick >= settings["minimum_native_tick"] and bombs == 0 and spares <= 1
            if eligible and risk is not None:
                eligible = tick - zero_stock_since >= settings["minimum_ticks_at_zero_bombs"] and not (word & 2)
                if eligible:
                    hud = torch.from_numpy(np.frombuffer(payload[GRAY_BYTES:], dtype=np.uint8).copy()).reshape(1,3,16,64).float() / 255
                    row["risk"] = float(risk(field, hud).flatten()[0])
                    eligible = row["risk"] >= settings["risk_threshold"]
            if eligible:
                (root / "prior-gray.bin").write_bytes((previous * 255).round().byte().numpy().tobytes())
                (root / "presample-rng.bin").write_bytes(rng.get_state().numpy().tobytes())
                write(root / "selected.json", row)
                relay.stdin.write(struct.pack("<I", 0x80000000))
                relay.stdin.flush()
                print(json.dumps(row), file=trace)
                break
            if target is not None and index == target["index"] and any(target[k] != v for k, v in row.items()):
                raise ValueError("Original clock, camera or stock changed across a snapshot restore")
            if target is not None and index == target["index"] and "risk" in target:
                row["risk"] = target["risk"]
            heads = model(field)
            origin = (pivot or target)["index"] if target is not None else None
            relative = index - origin if origin is not None else -1
            if reference is not None and relative <= 0:
                expected = reference[index]
                if any(row[k] != expected[k] for k in ("tick", "word", "spares", "bombs", "camera_sha256")):
                    raise ValueError(f"The original reference replay diverged before its intervention at t{tick}")
            if arm == "seek" and relative == 0:
                (root / "pivot-prior-gray.bin").write_bytes((previous * 255).round().byte().numpy().tobytes())
                (root / "pivot-presample-rng.bin").write_bytes(rng.get_state().numpy().tobytes())
                write(root / "pivot-selected.json", row)
                relay.stdin.write(struct.pack("<I", 0x80000000))
                relay.stdin.flush()
                print(json.dumps(row), file=trace)
                break
            if relative == 0:
                anchor_logits = heads
            intervened = direction is not None and 0 <= relative < 2
            sample_heads = anchor_logits if intervened else heads
            sampled = [int(torch.multinomial(z.softmax(1), 1, generator=rng).item()) for z in sample_heads[:4]]
            move, focus, shot, bomb = sampled
            requested = HOLD_BITS[direction if intervened else move] | (4 * focus) | shot | (2 * bomb)
            if reference is not None and relative < 0 and requested != reference[index]["requested"]:
                raise ValueError("The original reference replay sampled a different pre-intervention mask")
            row.update(requested=requested, unmodified_sample=sampled)
            print(json.dumps(row), file=trace)
            control = 0
            if retrospective and target is not None:
                if index == target["index"]:
                    control = 0x40000000
                if relative == 0 and pivot is not None:
                    control |= 0x20000000
            relay.stdin.write(struct.pack("<I", requested | control))
            relay.stdin.flush()
            previous = current
        relay.stdin.close()
        if relay.wait(timeout=12):
            raise RuntimeError("Original camera relay exited early")
    (output / "closed").touch()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=["prefix", "source", "seek", "natural", "repeat-neutral", *[f"d{i}" for i in range(9)]])
    run(cli.parse_args().arm)
