"""Verify native action-conditioned responses from one TH07 snapshot."""

import argparse
import csv
import json
from pathlib import Path
from runpy import run_path

import numpy as np

from scripts.score_th07_held_practice import event_rows, save
from scripts.th07_retail_fragment_intake import OBSERVER, require, sha, slot_words, table


ARMS = tuple([f"d{i}" for i in range(9)] + ["repeat-neutral"])
MOVE_WORDS = (80, 16, 144, 64, 0, 128, 96, 32, 160)
PACKET_BYTES = 32
ORIGINAL_CAMERA_BYTES = 13824


def decisions(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def independent_branch(study, branch, selected, prefix, horizon, base_seed, reference=None, pivot=None, followup=None):
    folder = study / branch
    rows = decisions(folder / "decisions.ndjson")
    end = rows[-1]
    direction = 4 if branch == "repeat-neutral" else int(branch[1:]) if branch.startswith("d") else None
    require(all(rows[0][k] == v for k, v in selected.items()) and rows[0]["index"] == len(prefix)
            and end["kind"] in (2, 4, 5), "Original branch did not start at the identical recorded snapshot")
    native = folder / "native"
    destination = native / "selected-camera.bin"
    payload = destination.read_bytes()
    require(len(payload) == PACKET_BYTES + ORIGINAL_CAMERA_BYTES, "Invalid original frozen camera packet")
    with (folder / "original-gray-hud.bin").open("rb") as f:
        require(f.read(ORIGINAL_CAMERA_BYTES) == payload[PACKET_BYTES:], "First original camera changed after restore")
    if reference is not None:
        scope = pivot["index"] - rows[0]["index"]
        names = ("tick", "word", "spares", "bombs", "camera_sha256")
        require(all(all(a[k] == b[k] for k in names) for a, b in zip(rows[:scope+1], reference[:scope+1], strict=True))
                and [r["requested"] for r in rows[:scope]] == [r["requested"] for r in reference[:scope]],
                "Original camera and actions diverged before the chosen pre-miss snapshot state")
        physical = (folder / "original-gray-hud.bin").read_bytes()[:(scope + 1) * ORIGINAL_CAMERA_BYTES]
        baseline = (study / "source/original-gray-hud.bin").read_bytes()[:len(physical)]
        require(physical == baseline and len(physical) == (scope + 1) * ORIGINAL_CAMERA_BYTES,
                "Original pre-miss visual history did not reproduce byte for byte")
    journal = run_path(str(OBSERVER / "record_proof.py"))["verify_archive"](native)
    actions = prefix + rows[:-1]
    applied = table(native / "applied.csv")
    require(np.array_equal(applied["requested_word"], [r["requested"] for r in actions])
            and np.array_equal(applied["camera_tick"], [r["tick"] for r in actions]), "Native replay masks or clocks differ")
    raw = table(native / "native-input.csv")
    live, slots = slot_words(native, raw, "practice")
    require(np.all(live["rank"] == 1) and np.all(live["continues"] == 0) and np.all(live["stage"] == 1),
            "Wrong original mode for a snapshot experiment")
    start_tick, end_tick = (pivot or selected)["tick"], end["tick"]
    native_words = slots[1]
    windows = []
    for row, next_row in zip(rows[:-1], rows[1:], strict=True):
        if row["tick"] < start_tick:
            continue
        ticks = range(row["tick"] + 1, next_row["tick"] + 1)
        words = [native_words.get(t) for t in ticks]
        windows.append(dict(index=row["index"], tick=row["tick"], duration=len(words), requested=row["requested"],
                            actual_words=words, pure=bool(words) and all(w == row["requested"] for w in words)))
    held = windows[:2]
    if direction is not None:
        require(all((r["requested"] & 240) == MOVE_WORDS[direction] for r in held), "Direction interventions did not correspond to the planned arm")
    horizon_full = followup or horizon
    all_misses = [r for r in event_rows(raw, "misses") if start_tick < r["tick"] <= start_tick + horizon_full]
    missed = [r for r in all_misses if r["tick"] <= start_tick + horizon]
    spends = [r for r in event_rows(live, "bombs_used") if start_tick < r["tick"] <= start_tick + horizon]
    first_hit = all_misses[0]["tick"] - start_tick if all_misses else None
    observed = end_tick - start_tick
    window_purity = all(r["pure"] and r["duration"] == 4 for r in windows[:-1])
    if windows:
        window_purity &= windows[-1]["pure"] and windows[-1]["duration"] in range(1, 5)
    if observed == horizon_full:
        endpoint_known = True
    else:
        endpoint_known = end["kind"] == 2 and bool(all_misses) and 0 < observed < horizon_full
    counts = sum(r["amount"] for r in missed)
    eligible = bool(endpoint_known and window_purity and len(held) == 2 and all(r["duration"] == 4 for r in held))
    return dict(seed=base_seed, direction=direction, qualified=eligible, actual_endpoint_kind=end["kind"],
                observed_native_ticks=observed, alive_until_tick=first_hit if first_hit is not None else observed,
                native_miss_within_horizon=bool(missed) if eligible else None, actual_misses=counts,
                native_miss_within_followup=bool(all_misses) if eligible else None,
                all_branches_native_miss_events=all_misses, actual_bomb_spend_events=spends,
                final_stock=[end["spares"], end["bombs"]], intervention=held, native_windows=windows,
                native_event_sha256=journal["journal_sha256"], source_sha256=sha(study / f"{branch}-evidence.tar.gz"))


def inspect(study):
    plan = json.loads((study / "protocol.json").read_bytes())
    selected = json.loads((study / "selected.json").read_bytes())
    prefix = decisions(study / "prefix" / "decisions.ndjson")
    require(prefix[-1] == selected and plan["role"] in ("engineering", "train") and plan["held_or_fit_rows"] == 0,
            "The snapshot is outside the signed engineering pilot")
    with (study / "selected-original.csv").open() as f:
        source = next(csv.DictReader(f))
    require(selected["bombs"] == int(source["bombs"]) == 0 and 0 <= int(source["power"]) <= 128
            and selected["spares"] == int(source["spares"]) <= 1 and selected["tick"] == int(source["tick"]),
            "The original snapshot stock or clock could not be verified")
    pivot = None
    reference = None
    followup = None
    if "reference_miss_lookback" in plan:
        pivot = json.loads((study / "reference-pivot.json").read_bytes())
        reference = decisions(study / "source/decisions.ndjson")
        followup = plan["followup_ticks"]
        native_source = table(study / "source/native/native-input.csv")
        misses = event_rows(native_source, "misses")
        max_lag = plan["reference_miss_lookback"] + 3
        require(len(misses) == 1 and source["spares"] == "0" and int(source["native_misses"]) == 0
                and pivot["reference_native_miss_counter_tick"] == misses[0]["tick"]
                and plan["reference_miss_lookback"] <= misses[0]["tick"] - pivot["tick"] <= max_lag,
                "No exact natural original miss and precommitted lookback")
    elif plan["role"] == "train":
        last_nonzero = max((r["tick"] for r in prefix if r["bombs"] > 0), default=None)
        require(last_nonzero is not None and selected["tick"] - last_nonzero >= plan["minimum_ticks_at_zero_bombs"]
                and selected["risk"] >= plan["risk_threshold"] and int(source["bomb_active"]) == 0
                and (selected["word"] & 2) == 0, "A potential original training anchor missed the presigned sampling conditions")
    scored = {arm: independent_branch(study, arm, selected, prefix[:-1], plan["horizon_native_ticks"], plan["seed"],
                                      reference=reference, pivot=pivot, followup=followup) for arm in ARMS}
    support = [[r["requested"] & 7 for r in branch["intervention"]] for branch in scored.values()]
    require(all(s == support[0] for s in support), "Shared initial auxiliary actions changed between branch directions")
    neutral, replication = scored["d4"], scored["repeat-neutral"]
    repeat = (neutral["qualified"] and replication["qualified"] and
              all(neutral[k] == replication[k] for k in ("native_windows", "actual_misses", "observed_native_ticks", "final_stock")) and
              sha(study / "d4/original-gray-hud.bin") == sha(study / "repeat-neutral/original-gray-hud.bin"))
    eligible = [scored[f"d{index}"]["native_miss_within_horizon"] for index in range(9)]
    result = dict(role=plan["role"], seed=plan["seed"], protocol_sha256=sha(study / "protocol.json"),
                original_anchor=source, horizon_native_ticks=plan["horizon_native_ticks"], arms=scored,
                same_neutral_repetition=bool(repeat), direction_qualified=sum(v is not None for v in eligible),
                mixed_pure_original_state=bool(repeat and None not in eligible and len(set(eligible)) > 1),
                held_or_fit_rows=0)
    if pivot is not None:
        natural = independent_branch(study, "natural", selected, prefix[:-1], plan["horizon_native_ticks"], plan["seed"],
                                     reference=reference, pivot=pivot, followup=followup)
        require(natural["qualified"] and natural["native_miss_within_horizon"] and natural["alive_until_tick"] ==
                pivot["reference_native_miss_counter_tick"] - pivot["tick"], "The natural original miss failed the same-state replay")
        result.update(lookback_intervention=pivot, natural=natural, followup_native_ticks=followup,
                      delayed_miss_arms=[k for k, v in scored.items() if v["qualified"] and not v["native_miss_within_horizon"]
                                         and v["native_miss_within_followup"]])
    return result


def run(study):
    result = inspect(study)
    save(study / "independent-result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "arms"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    run(parser.parse_args().study)
