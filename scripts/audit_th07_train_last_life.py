"""Read exact TH07 parent TRAIN trajectories to quantify stock on the final life."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.th07_retail_fragment_intake import PARENT, require, sha, table
from scripts.train_th07_phase_locomotion_ppo import LEGACY


def read(path):
    return json.loads(path.read_bytes())


def exposure(seed, tick, duration, spare, bomb, used, endpoint):
    final_life = spare == 0
    active = final_life & (bomb > 0)
    require(len(duration) == len(tick) == len(spare) == len(bomb) and np.all(duration > 0), "Invalid original stock tape")
    return dict(seed=seed, origin=endpoint, final_life_observed_ticks=int(duration[final_life].sum()),
                final_life_bomb_stock_ticks=int(duration[active].sum()),
                final_life_zero_bomb_ticks=int(duration[final_life & ~active].sum()),
                at_final_playable_starting_bombs=int(bomb[-1]),
                bombs_spent_on_final_life=int(np.asarray(used)[final_life].sum()),
                stock_at_first_final_life_decision=int(bomb[np.flatnonzero(final_life)[0]]) if np.any(final_life) else None)


def run(study, output):
    legacy = study / "th07-retail-curriculum-ppo/manifest.json"
    require(sha(legacy) == LEGACY, "Changed original TRAIN roster")
    archive = read(legacy)
    records = []
    hashes = [LEGACY]
    for row in archive["rows"]:
        if row["scene"] != "normal":
            continue
        path = legacy.parent / row["file"]
        receipt_path = legacy.parent / row["receipt"]
        receipt = read(receipt_path)
        require(sha(path) == row["sha256"] == receipt["sha256"] and sha(receipt_path) == row["receipt_sha256"]
                and row["seed"] == receipt["seed"] and row["role"] == receipt["role"] == "train"
                and receipt["policy_sha256"] == PARENT and receipt["outcome"] == "game_over"
                and row["seed"] not in archive["held_seeds"], "Ineligible original legacy stock source")
        with np.load(path, allow_pickle=False) as data:
            records.append(exposure(row["seed"], data["native_tick"], data["native_ticks_under_command"],
                                    data["spares"], data["bombs"], data["next_bombs_used"]-data["bombs_used"], "legacy_normal"))

    research = study / "th07-original-resource-train"
    fit_path = research / "fit/report.json"
    fit = read(fit_path)
    hashes.append(sha(fit_path))
    require(fit["role"] == "train" and fit["policy_sha256"] == PARENT, "Wrong resource source roles")
    for credit in fit["credit_audits"]:
        seed = credit["seed"]
        root = research / "raw" / f"{seed}-parent"
        receipt_path = root / "verified.json"
        receipt = read(receipt_path)
        raw_path = root / "native-input.csv"
        trace_path = root / "policy-trace.npz"
        require(sha(receipt_path) == credit["verified_receipt_sha256"] and receipt["role"] == "train" and receipt["seed"] == seed
                and receipt["sha256"] == PARENT and receipt["passed"] and not receipt["stage2"] and receipt["terminal_continues"] == 0
                and all(sha(path) == receipt["artifacts_sha256"][path.name] for path in (raw_path, trace_path)),
                "Changed original resource observation")
        raw = table(raw_path)
        with np.load(trace_path, allow_pickle=False) as trace:
            tick = trace["native_tick"]
            camera = trace["camera_ns"]
        selected = np.searchsorted(raw["ns"], camera, side="right") - 1
        require((selected >= 0).all() and np.array_equal(raw["tick"][selected], tick) and np.all(raw["stage"] == 1),
                "Original camera and stock time mismatch")
        states = raw[selected]
        records.append(exposure(seed, tick, np.diff(np.r_[tick, receipt["stage1_native_ticks"]]), states["lives"],
                                states["bombs"], np.diff(np.r_[states["bombs_used"], raw["bombs_used"][-1]]), "resource_normal"))
    require(len({r["seed"] for r in records}) == len(records), "Repeated original source")
    exposure_all = sum(r["final_life_observed_ticks"] for r in records)
    positive = sum(r["final_life_bomb_stock_ticks"] for r in records)
    first = [r["stock_at_first_final_life_decision"] for r in records]
    report = dict(role="train-diagnostics", parent=PARENT, signed_sources_sha256=hashes, original_credits=len(records),
                  final_life_original_ticks=exposure_all, final_life_stocked_original_ticks=positive,
                  final_life_stocked_fraction=positive/exposure_all,
                  first_final_life_bomb_stock_counts={str(k): first.count(k) for k in sorted(set(first), key=str)},
                  final_playable_bomb_stock_positive=sum(r["at_final_playable_starting_bombs"] > 0 for r in records),
                  scope="Published ordinary TRAIN sources only. Stock at verified decision boundaries holds until next read; timing is interval-censored within a decision.",
                  credits=records)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k,v in report.items() if k != "credits"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
