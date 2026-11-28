"""Score the disjoint original Lingering Cold grayscale phase-training holdout."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.intake_th07_lingering_cold import frozen_menu, verify_literal
from scripts.score_th07_held_practice import bindings, load, paired_comparison, save
from scripts.score_th07_letty_full_horizon import LINGERING_COLD, REQUIRED, verify
from scripts.score_th07_nonspell2_held import arm_clear
from scripts.th07_retail_fragment_intake import GAME, PARENT, require, sha


ARMS = ("parent", "boss-ppo")
SEEDS = tuple(range(21750501, 21750509))
HORIZON = 12500
BOOTSTRAP_SEED = 21750500


def observed_ordinal(row):
    phase = row["independently_confirmed_phase_prefix"]
    return (int("nonspell2_sub39" in phase) + int("normal_final_spell_id7" in phase)
            + int(row["outcome"] == "practice_stage_clear"))


def compare(rows):
    lookup = {(row["seed"], row["arm"]): row for row in rows}
    matched = [seed for seed in SEEDS if all((seed, arm) in lookup for arm in ARMS)]
    groups = {arm: [lookup[seed, arm] for seed in matched] for arm in ARMS}
    values = np.asarray([[r["ordinal"] for r in groups[arm]] for arm in ARMS], dtype=np.int8)
    outcomes = dict(
        pairs=len(matched),
        arms={arm: dict(
            phase_ordinal_counts=dict(Counter(str(row["ordinal"]) for row in group)),
            average_ordinal=sum(row["ordinal"] for row in group) / len(group) if group else None,
            verified_section_clears=arm_clear(sum(row["outcome"] == "practice_stage_clear" for row in group), len(group)),
        ) for arm, group in groups.items()},
        pairs_detail=[dict(seed=seed, parent=int(values[0, j]), candidate=int(values[1, j]),
                           delta=int(values[1, j]-values[0, j])) for j, seed in enumerate(matched)],
    )
    if matched:
        delta = values[1] - values[0]
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(delta), (20000, len(delta)))
        outcomes.update(candidate_minus_parent_mean=float(delta.mean()),
                        paired_bootstrap_percentile_95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
                        pairs_candidate_ahead=int((delta > 0).sum()), pairs_parent_ahead=int((delta < 0).sum()),
                        pairs_tied=int((delta == 0).sum()), bootstrap_seed=BOOTSTRAP_SEED)
    else:
        outcomes.update(candidate_minus_parent_mean=None, paired_bootstrap_percentile_95=None)
    return outcomes


def resource_handoffs(rows):
    return {arm: {phase: [
        dict(seed=row["seed"], tick=entry["first_ordered_tick"], stock=entry["first_stock"],
             prior_native_misses=entry["native_misses_at_first"])
        for row in rows if row["arm"] == arm
        if (entry := row["verified_playable_phase_witnesses"].get(phase)) and entry["enters_verified_prefix"]
    ] for phase in ("nonspell2_sub39", "normal_final_spell_id7")} for arm in ARMS}


def summarize(rows, index, registration, release):
    known = [row for row in rows if row["physical_endpoint_verified"]]
    strict = [row for row in known if row["qualified"]]
    bounds = {}
    for arm in ARMS:
        observed = [row["ordinal"] for row in known if row["arm"] == arm]
        bounds[arm] = [sum(observed) / len(SEEDS), (sum(observed) + 3 * (len(SEEDS) - len(observed))) / len(SEEDS)]
    low, high = [bounds["boss-ppo"][0] - bounds["parent"][1], bounds["boss-ppo"][1] - bounds["parent"][0]]
    return dict(
        role="held", original_scene=LINGERING_COLD, registered_pairs=len(SEEDS), completed_dispositions=len(rows),
        registration_sha256=registration, release_sha256=release, intake_index_sha256=sha(index),
        primary_original_phase_count_known_pairs=compare(known), strict_control_sensitivity=compare(strict),
        original_ordinal_all_assigned_bounds=bounds, original_ordinal_delta_all_assigned_bounds=[low, high],
        all_observed_native_resources=paired_comparison(known, registered_seeds=SEEDS, bootstrap_seed=BOOTSTRAP_SEED, arms=ARMS),
        strict_native_resources=paired_comparison(strict, registered_seeds=SEEDS, bootstrap_seed=BOOTSTRAP_SEED, arms=ARMS),
        original_handoff_resources=resource_handoffs(known),
        physical_known_endpoints=len(known), strict_originals=len(strict),
        unknown_originals=[f"{r['seed']}-{r['arm']}" for r in rows if not r["physical_endpoint_verified"]],
        original_capture_counter_observed_by_arm={
            arm: [dict(seed=r["seed"], observed_counts=r["observed_original_spell_counts"]) for r in known if r["arm"] == arm]
            for arm in ARMS
        },
        endpoint=("The registered ordinal counts original Sub39 after ID3, active final ID7, and the actual original Stage Clear tally. "
                  "A physical loss retains the previously witnessed phase count."),
        inference=("Intervals resample matched controller-seed pairs. Original game RNG stays uncontrolled. "
                   "Unresolved endpoints enter the all-assigned ordinal bounds with a possible value from zero to three."),
    )


def watch(study, models, registration_sha256, release_sha256):
    recorded, binding = bindings(study, models, registration_sha256=registration_sha256, release_sha256=release_sha256,
                                 seeds=SEEDS, horizon=HORIZON, arms=ARMS)
    train = study.parent / "th07-letty-lingering-cold-train"
    train_file = train / "registration.json"
    require(recorded["scene"] == LINGERING_COLD and recorded["native_rank"] == 1 and recorded["continues"] == 0
            and recorded["starting_power"] == 128 and recorded["original_sha256"] == GAME
            and [recorded["starting_spares"], recorded["starting_bombs"]] == [2, 3]
            and recorded["train_registration_sha256"] == sha(train_file),
            "Held gray roster changed its independently authenticated original scene")
    menu = frozen_menu(train, load(train_file))
    order = {row["seed"]: row for row in recorded["rows"]}
    expected = [(seed, arm) for seed in SEEDS for arm in order[seed]["order"]]
    output = study / "intake"
    output.mkdir(exist_ok=True)
    complete = {}
    published = None
    start = time.monotonic()
    while time.monotonic() - start < 14400:
        for seed, arm in expected:
            key = seed, arm
            if key in complete:
                continue
            folder = study / "raw" / f"{seed}-{arm}"
            receipt = output / f"{seed}-{arm}.json"
            identity = dict(seed=seed, arm=arm, role="held", registration_sha256=registration_sha256,
                            release_sha256=release_sha256)
            if receipt.is_file():
                row = load(receipt)
            elif (folder / "attempt-failed.json").is_file():
                fault = folder / "attempt-failed.json"
                row = dict(identity, qualified=False, physical_endpoint_verified=False, source_failure_sha256=sha(fault))
                save(receipt, row)
            elif all((folder / name).is_file() for name in (*REQUIRED, "lingering-cold-original-menu.json")):
                finish = folder / "finished-game.json"
                if load(finish)["outcome"] == "practice_stage_clear" and not (folder / "practice-result-visual.json").is_file():
                    continue
                term = dict(order[seed], arm=arm)
                try:
                    match = verify_literal(folder, term, menu)
                    row = verify(folder, models[arm], term, binding["registered_arm_sha256"][arm],
                                 expected_policy=binding["policies"][arm])
                    row.update(identity, ordinal=observed_ordinal(row), literal_menu_recomputed_iou=match)
                except (OSError, ValueError, KeyError, AssertionError) as exc:
                    row = dict(identity, qualified=False, physical_endpoint_verified=False, verification_error=str(exc),
                               source_recorded_endpoint_sha256=sha(finish))
                save(receipt, row)
            else:
                continue
            require(all(row[k] == value for k, value in identity.items()), "Existing held ordinal receipt changed provenance")
            complete[key] = row
            print(json.dumps({k: row.get(k) for k in ("seed", "arm", "qualified", "outcome", "ordinal")}), flush=True)
        if published != len(complete):
            missing = [f"{seed}-{arm}" for seed, arm in expected if (seed, arm) not in complete]
            rows = [complete[key] for key in expected if key in complete]
            index = output / "intake-index.json"
            save(index, dict(role="held", complete=not missing, missing=missing, dispositions=len(rows),
                             strict_originals=sum(r["qualified"] for r in rows),
                             known_originals=sum(r["physical_endpoint_verified"] for r in rows),
                             rows=[dict(seed=row["seed"], arm=row["arm"],
                                        receipt=f"{row['seed']}-{row['arm']}.json",
                                        sha256=sha(output / f"{row['seed']}-{row['arm']}.json")) for row in rows]))
            if not missing:
                save(study / "independent-held-results.json", summarize(rows, index, registration_sha256, release_sha256))
                return
            published = len(complete)
        time.sleep(8)
    raise TimeoutError("A registered held gray ordinal credit remained unresolved for four hours")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "parent", "candidate"):
        cli.add_argument(name, type=Path)
    cli.add_argument("registration_sha256")
    cli.add_argument("release_sha256")
    args = cli.parse_args()
    torch.set_num_threads(1)
    require(sha(args.parent) == PARENT, "The frozen original gray parent changed")
    watch(args.study, dict(zip(ARMS, (args.parent, args.candidate), strict=True)),
          args.registration_sha256, args.release_sha256)
