"""Verify nine distinct continuations from one doubly witnessed original TH07 pivot."""
import csv
import hashlib
import json
from pathlib import Path
from runpy import run_path
import struct
import tarfile

import numpy as np

from scripts import score_th07_direction_snapshot as original
from scripts.th07_retail_fragment_intake import OBSERVER, require, sha, slot_words, table


FIELDS = ("kind", "index", "tick", "word", "spares", "bombs", "camera_sha256")
CASE_ORDER = ("natural", "d4", "repeat-neutral", "d0", "d8", "d1", "d7", "d2", "d6", "d3", "d5")
RAW_NATIVE = ("archive.sealed", "events.bin", "applied.csv", "native-input.csv", "record-stage1.bin",
              "worker-exit.txt", "selected-camera.bin")


def load(path):
    return json.loads(path.read_bytes())


def camera_trace(folder):
    rows = original.decisions(folder / "decisions.ndjson")
    require(rows and [r["index"] for r in rows] == list(range(rows[0]["index"], rows[0]["index"] + len(rows))),
            "Missed or repeated original decision index")
    with (folder / "original-gray-hud.bin").open("rb") as f:
        for row in rows:
            if row["kind"] in (1, 4):
                image = f.read(original.ORIGINAL_CAMERA_BYTES)
                require(len(image) == original.ORIGINAL_CAMERA_BYTES and
                        hashlib.sha256(image).hexdigest() == row["camera_sha256"], "Native camera tape disagrees")
        require(not f.read(1), "Extra unbound native camera")
    return rows


def same_rows(left, right, keys):
    return len(left) == len(right) and all(all(a.get(k) == b.get(k) for k in keys) for a, b in zip(left, right))


def read_marker(path):
    with path.open() as stream:
        records = list(csv.DictReader(stream))
    require(len(records) == 1, "Expected a unique frozen native marker")
    return records[0]


def validate_marker(row, marker, packet):
    keys = ("decision", "tick", "native_word", "spares", "bombs", "camera_ns")
    public_keys = ("index", "tick", "word", "spares", "bombs", "camera_ns")
    require(all(int(marker[k]) == row[v] for k, v in zip(keys, public_keys))
            and int(marker["native_misses"]) == 0 and int(marker["power"]) in range(129)
            and row["spares"] == row["bombs"] == 0, "Wrong original stock, clock or pending control")
    require(len(packet) == 32 + original.ORIGINAL_CAMERA_BYTES and
            struct.unpack("<6IQ", packet[:32]) == tuple(row[k] for k in
                ("kind", "index", "tick", "word", "spares", "bombs", "camera_ns")) and
            hashlib.sha256(packet[32:]).hexdigest() == row["camera_sha256"], "Different pending original packet")


def archive_binding(study, arm):
    path = study / (arm + "-evidence.tar.gz")
    with tarfile.open(path) as archive:
        for name in ("decisions.ndjson", "original-gray-hud.bin", *("native/" + n for n in RAW_NATIVE)):
            member = archive.extractfile(arm + "/" + name)
            require(member is not None and hashlib.file_digest(member, "sha256").hexdigest() == sha(study / arm / name),
                    "Mismatch between original archive and scoring files for " + arm + "/" + name)
    return sha(path)


def original_prefix(native, last, commands):
    """Check the inherited whole original input journal against shared commands before the unconsumed pivot."""
    raw = table(native / "native-input.csv")
    live, slots = slot_words(native, raw, "practice")
    require(np.all(live["rank"] == 1) and np.all(live["stage"] == 1) and np.all(live["continues"] == 0),
            "Wrong original mode/rank/stage in physical journal")
    values = table(native / "applied.csv")
    before = values[values["camera_tick"] < last]
    require(np.array_equal(before["sequence"], [r["index"] for r in commands])
            and np.array_equal(before["requested_word"], [r["requested"] for r in commands])
            and np.array_equal(before["camera_tick"], [r["tick"] for r in commands])
            and np.array_equal(before["applied_tick"], before["camera_tick"])
            and np.array_equal(before["frozen_tick"], before["camera_tick"]), "Inherited applied prefix changed")
    words = slots[1]
    for r, end in zip(commands, [q["tick"] for q in commands[1:]] + [last]):
        require(end - r["tick"] == 4 and all(words.get(t) == r["requested"] for t in range(r["tick"] + 1, end + 1)),
                "Missing or different consumed original prefix word")
    return hashlib.sha256(before.tobytes()).hexdigest()


def shared(study, plan):
    base = load(study / "selected.json")
    initial = original.decisions(study / "prefix/decisions.ndjson")
    require(initial[-1] == base and plan["seed"] == load(study / "derived-registration.json")["seed"],
            "Wrong base or registered seed")
    issued = load(study / "derived-registration.json")
    require(issued["schema"] == "th07-shared-physical-pivot-v1" and 21769701 <= issued["seed"] <= 21769799 and
            issued["physical_pivot_restores"] == 11 and issued["physical_prefix_seeks"] == 1 and
            issued["lookback"] == plan["reference_miss_lookback"] and issued["horizon"] == plan["horizon_native_ticks"] and
            issued["followup_ticks"] == plan["followup_ticks"] and
            issued["original_protocol_sha256"] == sha(study / "protocol.json") and
            issued["arms"] == list(CASE_ORDER) and plan["role"] == "train" and plan["held_or_fit_rows"] == 0,
            "Incorrect protocol or enrolled physical case")
    source_dir = study / "source"
    source = camera_trace(source_dir)
    marker = read_marker(study / "selected-original.csv")
    validate_marker(base, marker, (source_dir / "native/selected-camera.bin").read_bytes())
    require(all(source[0][k] == v for k,v in base.items()) and source[-1]["kind"] == 2,
            "Reference is not an observed original exhausted-stock continuation")
    source_hash = archive_binding(study, "source")
    require((source_dir/"native/worker-exit.txt").read_text().strip() == "0", "Failed original reference")
    native = table(source_dir / "native/native-input.csv")
    original_proof = run_path(str(OBSERVER / "record_proof.py"))["verify_archive"](source_dir / "native")
    misses = original.event_rows(native, "misses")
    require(len(misses) == 1 and int(native[-1]["retry"]) and int(native[-1]["tick"]) == source[-1]["tick"],
            "Original physical miss / terminal unverified")
    pivot = load(study / "reference-pivot.json")
    pending = load(study / "pivot-selected.json")
    seek = camera_trace(study / "seek")
    scope = pivot["index"] - base["index"]
    require(0 < scope < len(source) and len(seek) == scope+1 and
            same_rows(seek, source[:scope+1], FIELDS) and
            same_rows(seek[:-1], source[:scope], ("requested","unmodified_sample")) and
            all(pivot[k] == source[scope][k] for k in FIELDS) and seek[-1] == pending,
            "Physical seek diverged from registered original prefix")
    elapsed = misses[0]["tick"] - pivot["tick"]
    require(pivot["reference_native_miss_counter_tick"] == misses[0]["tick"] and
            plan["reference_miss_lookback"] <= elapsed <= plan["reference_miss_lookback"]+3 and
            pivot["reference_native_terminal_tick"] == source[-1]["tick"], "Original lookback changed")
    packet = (study / "seek/pivot-pending-camera.bin").read_bytes()
    validate_marker(pending, read_marker(study / "seek/pivot-native.csv"), packet)
    with (source_dir / "original-gray-hud.bin").open("rb") as f:
        require(f.read((scope+1)*original.ORIGINAL_CAMERA_BYTES) ==
                (study / "seek/original-gray-hud.bin").read_bytes(), "Shared pending/source pixels differ")
        f.seek((scope-1)*original.ORIGINAL_CAMERA_BYTES)
        require(f.read(112*96) == (study / "pivot-prior-gray.bin").read_bytes(), "Wrong previous gray history")
    manifest = load(study / "shared-prefix-proof.json")
    for name in ("source-evidence.tar.gz","selected.json","selected-original.csv","reference-pivot.json","pivot-selected.json",
                 "pivot-prior-gray.bin","pivot-presample-rng.bin","seek/decisions.ndjson","seek/original-gray-hud.bin",
                 "seek/pivot-pending-camera.bin","seek/pivot-native.csv","protocol.json","derived-registration.json"):
        require(manifest["sha256"][name] == sha(study / name), "Unbound input before physical branches: " + name)
    require(manifest["seed"]==plan["seed"] and manifest["base_index"]==base["index"] and
            manifest["pivot_index"]==pending["index"] and manifest["pivot_tick"]==pending["tick"] and
            (study/"pivot-presample-rng.bin").stat().st_size==(study/"presample-rng.bin").stat().st_size,
            "Wrong shared pivot binding")
    commands = initial[:-1] + seek[:-1]
    original_prefix(source_dir/"native", pending["tick"], commands)
    return dict(base=base, marker=marker, source=source, scope=scope, pivot=pivot, pending=pending,
                commands=commands, packet=packet, source_archive=source_hash, source_journal=original_proof["journal_sha256"])


def inspect(study, expected_registration_sha256):
    require(sha(study/"derived-registration.json")==expected_registration_sha256,
            "A prospective registration SHA from before physical enrollment is required")
    plan = load(study / "protocol.json")
    context = shared(study,plan)
    pivot, pending = context["pivot"], context["pending"]
    scored, inherited = {}, {}
    for arm in CASE_ORDER:
        folder = study / arm
        native = folder / "native"
        require((native/"worker-exit.txt").read_text().strip() == "0" and
                (native/"selected-camera.bin").read_bytes() == context["packet"], "Wrong saved second snapshot")
        archive_binding(study, arm)
        rows = camera_trace(folder)
        require(all(rows[0][k] == v for k,v in pending.items()), "Suffix sampled from a different original pivot")
        inherited[arm] = original_prefix(native, pivot["tick"], context["commands"])
        scored[arm] = original.independent_branch(study, arm, pending, context["commands"], plan["horizon_native_ticks"],
            plan["seed"], pivot=pivot, followup=plan["followup_ticks"])
        if arm == "natural":
            ref = context["source"][context["scope"]:]
            require(len(rows)==len(ref) and same_rows(rows,ref,FIELDS+("requested","unmodified_sample")) and
                    scored[arm]["qualified"] and scored[arm]["native_miss_within_horizon"] and
                    scored[arm]["alive_until_tick"] == pivot["reference_native_miss_counter_tick"]-pivot["tick"],
                    "Natural replay did not reproduce the actual reference miss and its subsequent endpoint")
    require(len(set(inherited.values())) == 1, "The native applied prefix was not inherited from one physical seek")
    supports = [[w["requested"]&7 for w in scored[a]["intervention"]] for a in original.ARMS]
    require(all(s==supports[0] for s in supports), "Auxiliary actions differed between interventions")
    neutral, rep = scored["d4"],scored["repeat-neutral"]
    repeat = neutral["qualified"] and rep["qualified"] and all(neutral[k]==rep[k]
        for k in ("native_windows","actual_misses","observed_native_ticks","final_stock")) and (
        sha(study/"d4/original-gray-hud.bin")==sha(study/"repeat-neutral/original-gray-hud.bin"))
    eligible=[scored[f"d{i}"]["native_miss_within_horizon"] for i in range(9)]
    natural=scored.pop("natural")
    return dict(role=plan["role"],seed=plan["seed"],protocol_sha256=sha(study/"protocol.json"),original_anchor=context["marker"],
        horizon_native_ticks=plan["horizon_native_ticks"], arms=scored,same_neutral_repetition=bool(repeat),
        direction_qualified=sum(v is not None for v in eligible),
        mixed_pure_original_state=bool(repeat and None not in eligible and len(set(eligible))>1),
        held_or_fit_rows=0,lookback_intervention=pivot,natural=natural,followup_native_ticks=plan["followup_ticks"],
        delayed_miss_arms=[a for a,r in scored.items() if r["qualified"] and not r["native_miss_within_horizon"] and r["native_miss_within_followup"]],
        method="one shared witnessed original prefix; independent physical suffix per arm",
        shared_prefix_proof_sha256=sha(study/"shared-prefix-proof.json"),source_archive_sha256=context["source_archive"],
        source_journal_sha256=context["source_journal"],inherited_pre_pivot_applied_sha256=inherited["natural"],
        physical_shared_seeks=1,physical_pivot_restores=len(CASE_ORDER),unique_states=1)


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--registration-sha256",required=True)
    args=p.parse_args()
    original.save(args.study/"independent-result.json",inspect(args.study,args.registration_sha256))
