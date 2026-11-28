"""Compare actual post-intervention camera bytes under independently verified TH07 moves."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.th07_retail_fragment_intake import require, sha


def inspect(study):
    receipt = study / "independent-result.json"
    record = json.loads(receipt.read_bytes())
    base = json.loads((study / "selected.json").read_bytes())
    intervene = record["lookback_intervention"]
    offset = intervene["index"] - base["index"]
    images = {arm: np.fromfile(study / arm / "original-gray-hud.bin", dtype=np.uint8).reshape(-1, 13824)[offset:]
              for arm in record["arms"]}
    require(record["direction_qualified"] == 9 and record["same_neutral_repetition"] and
            all(len(v) and np.array_equal(v[0], images["d4"][0]) for v in images.values()),
            "An independent original branch pack is incomplete or not anchored")
    label = {arm: [item["requested"] for item in result["intervention"]] for arm, result in record["arms"].items()}
    common = min(map(len, images.values()))
    identical = {arm: [int(np.count_nonzero(a != b)) for a, b in zip(tape[:common], images["d4"][:common], strict=True)]
                 for arm, tape in images.items()}
    changed = {arm: next((4*i for i, n in enumerate(values) if n), None) for arm, values in identical.items()}
    return dict(seed=record["seed"], original_role=record["role"], receipt_sha256=sha(receipt),
                original_intervention_tick=intervene["tick"], original_shared_followup_observations=common,
                natural_miss_counter_delay=record["natural"]["alive_until_tick"],
                next_eight_native_ticks_command_masks=label, gray_hud_bytes_different_from_neutral=identical,
                earliest_camera_difference_ticks=changed,
                note="Camera differences are measured at the recorded native decision times. This tape does not establish collision onset or prove full internal state identity.")


def timings(study):
    receipt = json.loads((study / "independent-result.json").read_bytes())
    pivot = receipt["lookback_intervention"]["tick"]
    branches = ["source", "natural", *receipt["arms"]]
    ticks, prefix, ns = 0, 0, 0
    for branch in branches:
        tape = [json.loads(line) for line in (study / branch / "decisions.ndjson").read_bytes().splitlines()]
        start, end = tape[0], tape[-1]
        require(start["tick"] <= pivot < end["tick"] and end["camera_ns"] > start["camera_ns"],
                "Incomplete original timing tape")
        ticks += end["tick"] - start["tick"]
        prefix += pivot - start["tick"]
        ns += end["camera_ns"] - start["camera_ns"]
    qmp = [study / "save.jsonl", *sorted(study.glob("*-restore.jsonl"))]
    logged = sum(json.loads(path.read_bytes().splitlines()[0])["ms"] for path in qmp) / 1000
    seconds = ns / 1e9
    return dict(physical_tapes=len(branches), native_ticks=ticks, shared_prefix_ticks=prefix,
                fraction_before_intervention=prefix/ticks, capture_seconds=seconds, native_ticks_per_capture_second=ticks/seconds,
                logged_save_restore_count=len(qmp), logged_save_restore_seconds=logged,
                acquisition_seconds_lower_bound=seconds + logged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("studies", nargs="+", type=Path)
    args = parser.parse_args()
    report = [dict(inspect(path), capture_cost=timings(path)) for path in args.studies]
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report:
        print(json.dumps({k: row[k] for k in ("seed", "original_shared_followup_observations", "earliest_camera_difference_ticks")}))
