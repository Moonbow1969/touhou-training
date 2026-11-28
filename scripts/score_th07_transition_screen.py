"""Score the preregistered movement mechanism using actual consumed native words."""

import argparse
from pathlib import Path

import numpy as np

from scripts.audit_th07_movement_dwell import describe_dwell, dwell
from scripts.audit_th07_movement_fire import word_stats
from scripts.fit_th07_movement_persistence import dump
from scripts.th07_retail_fragment_intake import require, sha, slot_words, table
from scripts.train_th07_persistence_ppo import load


SIGNED = "4f043c3d3032255b05a2ba7aacf1a478dc4380324806b62b9ba0f94248177ad6"


def run(study, output):
    plan = study / "protocol.json"
    require(sha(plan) == SIGNED, "The original mechanism screen changed")
    registered = load(plan)
    first, last = registered["mechanism_ticks"]
    results = []
    for row in registered["lanes"]:
        case = study / "raw" / f"{row['seed']}-{row['arm']}"
        marker = case / "disposition.json"
        disposition = load(marker)
        require(all(row[key] == disposition[key] for key in ("arm", "seed", "host", "role", "sha256")), "Wrong original outcome identity")
        result = dict(seed=row["seed"], host=row["host"], disposition=disposition["status"], disposition_sha256=sha(marker))
        if disposition["status"] == "verified":
            path = case / "verified.json"
            require(sha(path) == disposition["verified_sha256"], "Original score proof changed")
            proof = load(path)
            require(proof["passed"] and proof["terminal_continues"] == 0 and proof["role"] == "train"
                    and proof["exact_fraction"] == 1 and proof["skipped_decisions"] == 0, "Original control or endpoint wasn't strict")
            for name, expected in proof["artifacts_sha256"].items():
                require(sha(case / name) == expected, "Original scoring input changed")
            result.update(stage2=proof["stage2"], stage1_native_ticks=proof["stage1_native_ticks"], end_stock=proof["terminal_stock"],
                          actual_bombs=proof["actual_bombs"], deaths=proof["stage1_deaths"])
            if proof["stage1_native_ticks"] >= last:
                _, native = slot_words(case, table(case / "native-input.csv"), "game_start")
                require(all(tick in native[1] for tick in range(first, last + 1)), "An active original slot is missing")
                words = np.array([native[1][tick] for tick in range(first, last + 1)])
                events = word_stats(words)
                portions = describe_dwell(dwell(words))
                medians = {key: value["duration_ticks_q10_median_q90"][1] if value is not None else None
                           for key, value in portions.items()}
                early = dict(move_fraction=events["movement"] / events["native_words"],
                             switch_fraction=events["direction_changes"] / events["adjacent_words"],
                             moving_median_ticks=medians["moving"], neutral_median_ticks=medians["neutral"])
                result["metrics"] = early
                result["gates"] = {key: early[key] is not None and low <= early[key] <= high
                                    for key, (low, high) in registered["early_target"].items()}
        results.append(result)
    pass_gate = all(len(row.get("gates", {})) == 4 and all(row["gates"].values()) for row in results)
    dump(output, dict(protocol_sha256=SIGNED, independent_complete_originals=len(results), mechanism_screen_passed=pass_gate,
                      native_interval=[first,last], rows=results,
                      interpretation="Two independent TRAIN starts measure the mechanism without a held comparison."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("output", type=Path)
    options = cli.parse_args()
    run(options.study, options.output)
