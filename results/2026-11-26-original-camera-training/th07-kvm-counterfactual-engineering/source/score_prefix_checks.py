"""Verify native consumption before comparing independently restarted original action recordings."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np

from scripts.th07_retail_fragment_intake import GAME, DATA, OBSERVER, camera_rows, require, sha, slot_words, table


def one(study, row, registration_sha):
    case = study / "raw" / row["id"]
    finish = json.loads((case / "finished-game.json").read_bytes())
    require(finish["registration_sha256"] == registration_sha and finish["role"] == "engineering" and finish["scenario"] == row["scenario"],
            "Original recording diverted from the engineering prefix roster")
    reset = json.loads((case / "qualification.json").read_bytes())
    require(reset["game_sha256"] == GAME and reset["data_sha256"] == DATA and reset["native_observed"] == [2, 3]
            and reset["rank"] == "Normal" and reset["team"] == "Reimu A" and reset["continues"] == 0,
            "No native repeatedly initialized scenario")
    logs = run_path(str(OBSERVER / "record_proof.py"))["verify_archive"](case)
    native, controls, applied = (table(case / name) for name in ("native-input.csv", "controls.csv", "applied.csv"))
    path = case / "recorded-prefix-trace.npz"
    with np.load(path, allow_pickle=False) as trace:
        arrays = {key: trace[key] for key in ("frames", "native_tick", "camera_ns", "requested")}
    states = camera_rows(native, controls, applied, arrays)
    live, slots = slot_words(case, native, "practice")
    planned = study / row["prefix_file"]
    expected = np.load(planned, allow_pickle=False)[:len(controls)]
    require(sha(planned) == row["prefix_sha256"] and np.array_equal(expected, controls["requested"]) and np.array_equal(expected, applied["requested_word"]),
            "A native replay repeat used different original commands")
    ticks = arrays["native_tick"]
    next_ticks = np.r_[ticks[1:], finish["terminal_observed_tick"]]
    pure = [end > start and all(slots[1].get(t) == wanted for t in range(int(start) + 1, int(end) + 1))
            for start, end, wanted in zip(ticks, next_ticks, expected, strict=True)]
    summary = dict(id=row["id"], frames=len(ticks), outcome=finish["outcome"], elapsed=int(next_ticks[-1] - ticks[0]),
                   exact_four_tick_windows=int(np.count_nonzero((next_ticks - ticks == 4) & np.asarray(pure))),
                   pure_native_windows=int(np.count_nonzero(pure)), raw_trace_sha256=sha(path),
                   native_event_archive_sha256=logs["journal_sha256"], menu_sha256=sha(case / "configured-practice.png"))
    stock = np.column_stack((states["lives"], states["bombs"], states["misses"]))
    by_tick = {}
    for state in live:
        tick = int(state["tick"])
        if ticks[0] <= tick <= next_ticks[-1]:
            value = tuple(int(state[key]) for key in ("lives", "bombs", "misses"))
            by_tick.setdefault(tick, set()).add(value)
    stable_stock = {tick: next(iter(values)) for tick, values in by_tick.items() if len(values) == 1}
    return summary, arrays["frames"], ticks, stock, slots[1], stable_stock


def compare(study):
    reg = study / "registration.json"
    expected = json.loads(reg.read_bytes())
    receipts, groups = {}, {}
    for row in expected["rows"]:
        case = study / "raw" / row["id"]
        if not (case / "qualification.json").is_file():
            receipts[row["id"]] = dict(unresolved_original=True)
            continue
        result = one(study, row, sha(reg))
        receipts[row["id"]] = result[0]
        groups.setdefault(row["scenario"], []).append(result)
    comparisons = {}
    for section, results in groups.items():
        if len(results) != 2:
            continue
        a, b = results
        n = min(len(a[2]), len(b[2]))
        visuals = np.all(a[1][:n] == b[1][:n], axis=(1, 2))
        clocks = a[2][:n] == b[2][:n]
        stock = np.all(a[3][:n] == b[3][:n], axis=1)
        equal = visuals & clocks & stock
        earliest = np.flatnonzero(~equal)
        shared_words = sorted(a[4].keys() & b[4].keys())
        different_words = [t for t in shared_words if a[4][t] != b[4][t]]
        stock_changed = [t for t in sorted(a[5].keys() & b[5].keys()) if a[5][t] != b[5][t]]
        comparisons[section] = dict(common_cameras=n, at_same_original_tick=int(clocks.sum()),
                                    identical_gray_pixels=int(visuals.sum()), native_stock_and_miss_tuple_equal=int(stock.sum()),
                                    simultaneous_frame_clock_stock_equal=int(equal.sum()),
                                    first_diverging_camera_index=None if not len(earliest) else int(earliest[0]),
                                    first_diverging_native_tick=None if not len(earliest) else int(a[2][earliest[0]]),
                                    first_diverging_actual_input_tick=different_words[0] if different_words else None,
                                    first_diverging_stable_native_stock_tick=stock_changed[0] if stock_changed else None,
                                    qualified_repeatability=bool(n == 600 and equal.mean() >= .99
                                          and all(result[0]["pure_native_windows"] == 600 for result in (a,b))))
    summary = dict(registration_sha256=sha(reg), sources=receipts, comparisons=comparisons,
                   scope="Engineering only. Independent original starts share an immutable TRAIN command prefix. Hidden native RNG is uncontrolled.")
    (study / "repeatability-results.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparisons, sort_keys=True))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("study", type=Path)
    compare(args.parse_args().study)
