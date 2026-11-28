"""Compare passive and legacy cameras at registered original Normal decisions."""

import argparse
import csv
import hashlib
from pathlib import Path
import struct

import numpy as np

from scripts.score_th07_held_practice import load, save
from scripts.th07_retail_fragment_intake import require, sha


META = struct.Struct("<16I3Q")
LEGACY_BYTES = 112*96
CAMERA_BYTES = LEGACY_BYTES + 3*16*64
CASE = "21770601-parent"


def records(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def clock_table(rows):
    table = {}
    for row in rows:
        if int(row["stage"]) != 1 or int(row["retry"]) or row["stageclock"] != row["tick"]:
            continue
        words = (int(row["word"]), int(row["previous_word"]))
        if words != (int(row["record_slot"]), int(row["previous_slot"])):
            continue
        tick = int(row["tick"])
        previous = table.setdefault(tick, words)
        require(previous == words, "Conflicting original input at one clock")
    return table


def published_comparison(shadow, tick, ordinal, command, gray, native):
    name = f"slot-{ordinal:03d}"
    row = dict(native_tick=tick, target_ordinal=ordinal,
               ordinary_gray_sha256=hashlib.sha256(gray).hexdigest())

    def missing(reason):
        return dict(row, paired=False, reason=reason)

    if command is None:
        return missing("no_original_action_deadline")
    path, certificate = shadow / (name + ".bin"), shadow / (name + ".published")
    if not path.is_file() or not certificate.is_file():
        return missing("no_exact_published_display_slot")
    raw = path.read_bytes()
    if len(raw) != META.size + CAMERA_BYTES:
        return missing("wrong_original_frame_shape")
    values = META.unpack_from(raw)
    before, after = values[4:9], values[9:14]
    if values[:2] != (ordinal,tick) or not (before[4] and after[4] and before[1] == after[1] == 1
                    and tick-2 <= before[0] <= after[0] <= tick):
        return missing("unverified_original_frame_age")
    if any(native.get(stamp[0]) != (stamp[2],stamp[3]) for stamp in (before,after)):
        return missing("source_word_not_independently_witnessed")
    publish_ns = int(certificate.read_text(encoding="ascii").strip())
    deadline = command["action_send_monotonic_ns"]
    if not values[16] <= values[17] <= values[18] <= publish_ns <= deadline:
        return missing("not_published_before_original_command")
    newer = raw[META.size:META.size + LEGACY_BYTES]
    return dict(row, paired=True, original_render_request=values[2], original_read_request=values[3],
                source_age_ticks=tick-after[0], publish_lead_ms=(deadline-publish_ns)/1e6,
                bytes_changed=int(np.count_nonzero(np.frombuffer(newer,'u1') != np.frombuffer(gray,'u1'))),
                equal=gray==newer, synchronized_gray_sha256=hashlib.sha256(newer).hexdigest())


def run(study, expected, seed=None):
    protocol = study / "protocol.json"
    require(sha(protocol) == expected, "The original paired-camera roster changed")
    plan = load(protocol)
    lane, = [row for row in plan["lanes"] if row["seed"] == (seed or 21770601)]
    require(lane["role"] == "train" and lane["seed"] in range(21770601,21770608)
            and lane["arm"] == "parent", "Unexpected original source")
    origin = lane.get("shadow_arm_tick",128)
    first,last = origin+4,origin+120
    source = study/"raw"/f"{lane['seed']}-{lane['arm']}"
    transfer = load(source/"source-transfer.json")
    require(transfer["protocol_sha256"] == expected and all(
        sha(source/name) == digest for name,digest in transfer["member_sha256"].items()
    ), "Original branch evidence changed after transfer")
    disposition = load(source/"disposition.json")
    require(all(disposition[k] == v for k,v in lane.items()), "Physical witness source mismatches registration")
    shadow = source / "presentation-shadow"
    filename = "original-shadow-result.json" if seed is None else f"shadow-{seed}-result.json"
    if disposition["shadow_deadlines_sha256"] is None:
        report = dict(protocol_sha256=expected, source_seed=lane["seed"], host=lane["host"], arm_native_tick=origin,
                      physical_sources=int(disposition["actual_gameplay"]), exact_original_controls=False,
                      exact_original_disposition=disposition["status"], registered_windows=30, compared_windows=0,
                      different_gray_windows=0, unavailable_windows=30, fraction_different_when_observed=None,
                      disagreement_bounds_over_registered=[0,1], decisions=[
                          dict(native_tick=t, target_ordinal=t-origin-2, paired=False, reason="no_sealed_original_action_deadlines")
                          for t in range(first,last+1,4)])
        save(study/filename,report)
        return
    manifest = load(shadow / "shadow-source-hashes.json")
    require(all(sha(shadow/name) == digest for name,digest in manifest.items()), "Display evidence changed")
    deadlines_path = shadow / "ordinary-action-deadlines.json"
    require(sha(deadlines_path) == disposition["shadow_deadlines_sha256"], "Original send times differ")
    deadlines = load(deadlines_path)
    require((deadlines["origin_tick"], deadlines["first_expected_tick"], deadlines["last_expected_tick"]) ==
            (origin,first,last), "The original camera interval differs")
    commands = {row["native_tick"]:row for row in deadlines["commands"]}
    require(len(commands) == len(deadlines["commands"]), "Repeated original command")
    legacy = {int(row["tick"]):row for row in records(source/"controls.csv")
              if first <= int(row["tick"]) <= last}
    native = clock_table(records(source/"native-input.csv"))
    with np.load(source/"policy-trace.npz", allow_pickle=False) as trace:
        older = {int(tick):(i,frame.tobytes()) for i,(tick,frame) in enumerate(zip(trace["native_tick"], trace["frames"], strict=True))
                 if first <= tick <= last}
    result = []
    for tick in range(first,last+1,4):
        ordinal = tick-origin-2
        if tick not in older or tick not in native or tick not in commands:
            result.append(dict(native_tick=tick, target_ordinal=ordinal, paired=False,
                               reason="no_registered_legacy_observation_or_input"))
            continue
        sequence, frame = older[tick]
        command, actual = commands[tick], legacy[tick]
        require(len(frame) == LEGACY_BYTES and sequence == command["packet_seq"] == int(actual["seq"])
                and hashlib.sha256(frame).hexdigest() == command["old_gray_sha256"]
                and native[tick][0] == command["current_word"]
                and int(actual["requested"]) == command["requested_mask"], "Legacy frame or original action changed")
        result.append(published_comparison(shadow, tick, ordinal, command, frame,native))
    n = len(result)
    paired = sum(row["paired"] for row in result)
    different = sum(row["paired"] and not row["equal"] for row in result)
    unknown = n - paired
    report = dict(protocol_sha256=expected, source_seed=lane["seed"], host=lane["host"], arm_native_tick=origin,
                  physical_sources=1, exact_original_controls=disposition["status"]=="verified",
                  exact_original_disposition=disposition["status"], original_send_clock_sha256=sha(deadlines_path),
                  shadow_manifest_sha256=sha(shadow/"shadow-source-hashes.json"), registered_windows=n,
                  compared_windows=paired, different_gray_windows=different, unavailable_windows=unknown,
                  fraction_different_when_observed=different/paired if paired else None,
                  disagreement_bounds_over_registered=[different/n,(different+unknown)/n],
                  probe_exit=deadlines["probe_exit"], arm_events=deadlines["events"], decisions=result)
    save(study/filename,report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("registration_sha256")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    run(args.study, args.registration_sha256,args.seed)
