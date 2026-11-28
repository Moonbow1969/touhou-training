"""Measure the native effect of one assigned Bomb action at an identical TH07 state."""

import argparse
import json
from pathlib import Path

from check_vm_continuations import load_arm
from scripts.score_th07_held_practice import event_rows
from scripts.th07_retail_fragment_intake import require, sha, slot_words, table


def compare(root, spend=False):
    folder = root / ("bomb-spend-pilot" if spend else "bomb-pilot")
    registration = root / ("accepted-bomb-spend-pilot.json" if spend else "accepted-bomb-pilot.json")
    protocol = json.loads(registration.read_bytes())
    anchor, horizon = protocol["anchor_decision"], protocol["future_decisions"]
    hold, hold_ledger = load_arm(folder, "hold", anchor, horizon)
    cast, cast_ledger = load_arm(folder, "cast", anchor, horizon)
    require((folder / "hold-anchor.txt").read_bytes() == (folder / "cast-anchor.txt").read_bytes()
            and hold["exact_anchor_original_sha256"] == cast["exact_anchor_original_sha256"],
            "The two physical continuations did not start at the same original state")
    for a, b in zip(hold_ledger[:-1], cast_ledger[:-1], strict=True):
        changed = a["sequence"] == anchor
        require(b["requested"] == (a["requested"] | 2 if changed else a["requested"])
                and (not changed or not a["requested"] & 2), "More than the registered Bomb bit changed")
    outcomes = {}
    for key, result, led in (("hold", hold, hold_ledger), ("cast", cast, cast_ledger)):
        path = folder / key
        native = table(path / "native-input.csv")
        live, slots = slot_words(path, native, "practice")
        start, end = result["native_clock_first"], result["native_clock_end"]
        states = live[(live["tick"] >= start) & (live["tick"] <= end)]
        spent = event_rows(states, "bombs_used")
        misses = event_rows(states, "misses")
        outcomes[key] = dict(result, original_bomb_spends=spent, original_misses=misses,
                             actual_native_words_first_window=[slots[1][t] for t in range(start + 1, start + 5)],
                             original_start_stock=[led[0]["spares"], led[0]["bombs"]],
                             original_end_stock=[led[-1]["spares"], led[-1]["bombs"]])
    cast_early = sum(event["amount"] for event in outcomes["cast"]["original_bomb_spends"] if event["tick"] <= cast["native_clock_first"] + 8)
    hold_early = sum(event["amount"] for event in outcomes["hold"]["original_bomb_spends"] if event["tick"] <= hold["native_clock_first"] + 8)
    summaries = dict(
        registration_sha256=sha(registration), role="engineering",
        actual_isolated_bomb_spend=bool(cast_early == 1 and hold_early == 0),
        both_original_480_native_ticks=all(value["original_native_ticks"] == 480 and value["exact_four_tick_continuation_windows"] == horizon
                                          for value in outcomes.values()),
        arms=outcomes, native_miss_count_delta_cast_minus_hold=(sum(r["amount"] for r in outcomes["cast"]["original_misses"])
                                                           -sum(r["amount"] for r in outcomes["hold"]["original_misses"])),
        scope="One verified same-state Bomb engineering intervention. Identical requested commands after the assigned action. This is outside policy gradients and is not a performance estimate."
    )
    output = "bomb-spend-branch-engineering-result.json" if spend else "bomb-branch-engineering-result.json"
    (root / output).write_text(json.dumps(summaries, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, sort_keys=True))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("study", type=Path)
    args.add_argument("--spend", action="store_true")
    supplied = args.parse_args()
    compare(supplied.study, supplied.spend)
