"""Test a frozen practice HUD decoder on deadline-certified ordinary TH07 cameras."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import tarfile
import zlib

import numpy as np
import torch

from scripts.fit_th07_hud_adapter import metrics
from scripts.th07_hud_actor import HUD_SHAPE, HudActorCritic
from scripts.th07_retail_fragment_intake import PARENT, require, sha, table


REC = struct.Struct("<16I3Q4I2Q")
GRAY = 112 * 96
COHORTS = {
    "th07-ordinary-contact-ack-pilot": (21770631, 21770632),
    "th07-ordinary-contact-fast-read-pilot": (21770637, 21770638),
}


def load(path):
    return json.loads(path.read_bytes())


def data(study, seed):
    case = study / "raw" / f"{seed}-parent"
    transfer_path = case / "source-transfer.json"
    transfer = load(transfer_path)
    require(transfer["seed"] == seed and transfer["protocol_sha256"] == sha(study / "protocol.json")
            and all(sha(case / name) == digest for name, digest in transfer["member_sha256"].items()),
            "Frozen ordinary original changed")
    disposition = load(case / "disposition.json")
    require(disposition["role"] == "train" and disposition["sha256"] == PARENT and disposition["status"] == "verified",
            "Expected signed ordinary original from the frozen parent")
    scoring = study / "scores" / str(seed)
    certified = scoring / "actor-ack-windows.json"
    result = load(scoring / "actor-ack-result.json")
    require(result["per_window_sha256"] == sha(certified), "External consumer receipt changed")
    witnesses = {row["packet_sha256"]: row for row in load(certified) if row["status"] == "observed"}
    native = defaultdict(set)
    native_rows = table(case / "native-input.csv")
    for row in native_rows:
        if row["stage"] == 1 and row["stageclock"] == row["tick"] and row["flags"] & 4 and not row["retry"]:
            native[int(row["tick"])].add((int(row["lives"]), int(row["bombs"])))
    raw = case / "display-source.tar.gz"
    custody = load(case / "display-custody.json")
    require(sha(raw) == custody["display_source_sha256"], "Ordinary display source changed")
    with tarfile.open(raw, "r:gz") as archive:
        receipts, pixels = (archive.extractfile(f"./{name}").read() for name in ("display-receipts.bin", "frames.z"))
    require(all(hashlib.sha256(blob).hexdigest() == custody["members"][name]
                for blob, name in zip((receipts, pixels), ("display-receipts.bin", "frames.z"), strict=True)),
            "Native display receipt or packet storage changed")
    hud, labels, joined = [], [], Counter()
    for row in REC.iter_unpack(receipts):
        failed, size, offset = row[21:24]
        if failed or not size:
            continue
        packet = zlib.decompress(pixels[offset:offset + size])
        digest = hashlib.sha256(REC.pack(*row) + packet).hexdigest()
        if digest not in witnesses:
            continue
        joined["matches_external_ack"] += 1
        t = witnesses[digest]["tick"] - 1
        require(row[4] == row[9] == t and row[8] == row[13] == 1
                and len(packet) == GRAY + int(np.prod(HUD_SHAPE)), "Accepted read is inconsistent")
        if len(native[t]) != 1:
            joined["missing_same_read_native_stock"] += 1
            continue
        hud.append(np.frombuffer(packet[GRAY:], dtype=np.uint8).reshape(HUD_SHAPE))
        labels.append(next(iter(native[t])))
    require(joined["matches_external_ack"] == len(witnesses), "Accepted original camera was not recovered")
    return np.stack(hud), np.asarray(labels), dict(seed=seed, host=disposition["host"], packet_counts=dict(joined),
                                                   source_sha256=sha(transfer_path), ack_sha256=sha(certified))


def summarize(labels, guesses):
    result = metrics(labels, guesses)
    eligible = labels[:, 1] > 0
    predicted = guesses[:, 1] > 0
    result["bomb_available"] = dict(true_positive=int((eligible & predicted).sum()),
                                    false_negative=int((eligible & ~predicted).sum()),
                                    false_positive=int((~eligible & predicted).sum()),
                                    true_negative=int((~eligible & ~predicted).sum()))
    return result


def run(study, parent, fit, out):
    torch.set_num_threads(2)
    weights = fit / "hud-initialized.pt"
    original = load(fit / "report.json")
    export = fit / "hud-initialized.ts"
    require(sha(parent) == original["parent_sha256"] == PARENT and sha(export) == original["checkpoint_sha256"],
            "Frozen HUD initialization changed")
    actor = HudActorCritic(torch.jit.load(str(parent), map_location="cpu")).eval()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    released = torch.jit.load(str(export), map_location="cpu").state_dict()
    require(state.keys() == released.keys() and all(torch.equal(w, released[key]) for key, w in state.items()),
            "Frozen HUD decoder parameters differ from the released export")
    actor.load_state_dict(state)
    rows, totals = [], []
    for name, seeds in COHORTS.items():
        for seed in seeds:
            hud, labels, receipt = data(study / name, seed)
            with torch.inference_mode():
                guesses = torch.cat([actor.decode_inventory(x.float() / 255.).argmax(-1)
                                     for x in torch.from_numpy(hud).split(128)]).numpy()
            totals.append((labels, guesses))
            row = dict(receipt, cohort=name, samples=len(hud), **summarize(labels, guesses))
            rows.append(row)
            print(json.dumps(dict(seed=seed, samples=len(hud), bomb_accuracy=row["bombs"]["accuracy"],
                                  spare_accuracy=row["spares"]["accuracy"], bomb_available=row["bomb_available"])), flush=True)
    outcome = dict(role="auxiliary original domain-transfer audit; no policy actions, fitting, or gameplay held enrollment",
                   actor_weights_sha256=sha(weights), parent_sha256=PARENT,
                   total_camera_packets=sum(e["samples"] for e in rows), original_rows=rows,
                   pooled=summarize(*(np.concatenate(z) for z in zip(*totals, strict=True))))
    with out.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(outcome, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "parent", "fit", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
