"""Score a disjoint original Lingering Cold phase-training holdout."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.intake_th07_lingering_cold import HUD_SHAPE, RGB_ACTOR, frozen_menu, verify_literal
from scripts.score_th07_held_practice import bindings, describe, load, native_phase_duration_purity, paired_comparison, save
from scripts.score_th07_letty_full_horizon import LINGERING_COLD, REQUIRED, verify
from scripts.score_th07_nonspell2_held import arm_clear
from scripts.th07_retail_fragment_intake import GAME, PARENT, require, sha, slot_words, table


ARMS = ("parent", "boss-ppo")
SEEDS = tuple(range(21750501, 21750509))
RGB_ARMS = ("parent-hud", "boss-hud-ppo")
RGB_SEEDS = tuple(range(21750601, 21750613))
BOMB_ARMS = ("parent-hud", "bomb-only-ppo")
BOMB_SEEDS = tuple(range(21750701, 21750709))
BOMB_ORDINAL_TARGET = 0.5
HORIZON = 12500


def observed_ordinal(row):
    phase = row["independently_confirmed_phase_prefix"]
    return (int("nonspell2_sub39" in phase) + int("normal_final_spell_id7" in phase)
            + int(row["outcome"] == "practice_stage_clear"))


def compare(rows, *, arms=ARMS, seeds=SEEDS):
    lookup = {(row["seed"], row["arm"]): row for row in rows}
    matched = [seed for seed in seeds if all((seed, arm) in lookup for arm in arms)]
    groups = {arm: [lookup[seed, arm] for seed in matched] for arm in arms}
    values = np.asarray([[r["ordinal"] for r in groups[arm]] for arm in arms], dtype=np.int8)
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
        bootstrap_seed = seeds[0] - 1
        draws = np.random.default_rng(bootstrap_seed).integers(0, len(delta), (20000, len(delta)))
        outcomes.update(candidate_minus_parent_mean=float(delta.mean()),
                        paired_bootstrap_percentile_95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
                        pairs_candidate_ahead=int((delta > 0).sum()), pairs_parent_ahead=int((delta < 0).sum()),
                        pairs_tied=int((delta == 0).sum()), bootstrap_seed=bootstrap_seed)
    else:
        outcomes.update(candidate_minus_parent_mean=None, paired_bootstrap_percentile_95=None)
    return outcomes


def resource_handoffs(rows, arms):
    return {arm: {phase: [
        dict(seed=row["seed"], tick=entry["first_ordered_tick"], stock=entry["first_stock"],
             prior_native_misses=entry["native_misses_at_first"])
        for row in rows if row["arm"] == arm
        if (entry := row["verified_playable_phase_witnesses"].get(phase)) and entry["enters_verified_prefix"]
    ] for phase in ("nonspell2_sub39", "normal_final_spell_id7")} for arm in arms}


def bomb_resources(rows, arms, seeds):
    lookup = {(row["seed"], row["arm"]): row for row in rows}
    paired = [seed for seed in seeds if all((seed, arm) in lookup for arm in arms)]

    def stock_misses(row):
        return sum(event["amount"] for event in row["death_events"] if event["prior_bombs"] > 0)

    def resources(group):
        counts = describe(group)
        losses = sum(stock_misses(row) for row in group)
        total = counts["actual_deaths"]
        return dict(counts, deaths_with_positive_bomb_stock=losses, deaths_with_stock_measured=total,
                    death_with_positive_stock_fraction=losses / total if total else None)

    return dict(
        by_arm_all_known={arm: resources([r for r in rows if r["arm"] == arm]) for arm in arms},
        by_arm_matched={arm: resources([lookup[seed, arm] for seed in paired]) for arm in arms},
        per_matched_seed=[dict(seed=seed, arms={arm: dict(
            deaths_with_positive_bomb_stock=stock_misses(lookup[seed, arm]),
            actual_deaths=lookup[seed, arm]["actual_deaths"],
            native_bomb_units_spent=lookup[seed, arm]["native_bomb_units_spent"],
            end_stock=lookup[seed, arm]["end_stock"],
        ) for arm in arms}) for seed in paired],
        definition=("A stocked miss is a signed native miss increment whose preceding playable native sample reports "
                    "positive Bomb stock. Native stock spends and final inventory come from the same original trace."),
    )


def summarize(rows, index, registration, release, *, arms=ARMS, seeds=SEEDS, rgb=False):
    known = [row for row in rows if row["physical_endpoint_verified"]]
    strict = [row for row in known if row["qualified"]]
    bounds = {}
    for arm in arms:
        observed = [row["ordinal"] for row in known if row["arm"] == arm]
        bounds[arm] = [sum(observed) / len(seeds), (sum(observed) + 3 * (len(seeds) - len(observed))) / len(seeds)]
    parent, candidate = (bounds[arm] for arm in arms)
    low, high = candidate[0] - parent[1], candidate[1] - parent[0]
    sampling = dict(registered_seeds=seeds, bootstrap_seed=seeds[0] - 1, arms=arms)
    result = dict(
        role="held", original_scene=LINGERING_COLD, registered_pairs=len(seeds), completed_dispositions=len(rows),
        registration_sha256=registration, release_sha256=release, intake_index_sha256=sha(index),
        primary_original_phase_count_known_pairs=compare(known, arms=arms, seeds=seeds),
        strict_control_sensitivity=compare(strict, arms=arms, seeds=seeds),
        original_ordinal_all_assigned_bounds=bounds, original_ordinal_delta_all_assigned_bounds=[low, high],
        all_observed_native_resources=paired_comparison(known, **sampling),
        strict_native_resources=paired_comparison(strict, **sampling),
        original_handoff_resources=resource_handoffs(known, arms),
        physical_known_endpoints=len(known), strict_originals=len(strict),
        unknown_originals=[f"{r['seed']}-{r['arm']}" for r in rows if not r["physical_endpoint_verified"]],
        original_capture_counter_observed_by_arm={
            arm: [dict(seed=r["seed"], observed_counts=r["observed_original_spell_counts"]) for r in known if r["arm"] == arm]
            for arm in arms
        },
        endpoint=("The registered ordinal counts original Sub39 after ID3, active final ID7, and the actual original Stage Clear tally. "
                  "A physical loss retains the previously witnessed phase count."),
        inference=("Intervals resample matched controller-seed pairs. Original game RNG stays uncontrolled. "
                   "Unresolved endpoints enter the all-assigned ordinal bounds with a possible value from zero to three."),
    )
    if rgb:
        purity_qualified = [row for row in known if "native_duration_purity" in row
                            and row["native_duration_purity"]["first_nonpure_native_window"] is None]
        result["policy_observation"] = "playfield-rgb-stock-hud"
        result["original_raw_hud_sources"] = sum("original_hud_capture" in row for row in known)
        result["variable_duration_control_sensitivity"] = compare(purity_qualified, arms=arms, seeds=seeds)
        result["fully_matched_duration_sources"] = {arm: sum(row["arm"] == arm for row in purity_qualified) for arm in arms}
        result["duration_sensitivity_scope"] = ("Every original native slot of a decision must agree with its sampled key mask. "
                                                "Duration may vary. Qualification occurs after assignment and is descriptive.")
    if arms == BOMB_ARMS:
        result["primary_ordinal_delta_target"] = BOMB_ORDINAL_TARGET
        result["bomb_stock_resources"] = bomb_resources(known, arms, seeds)
        result["native_slot_purity"] = {}
        for arm in arms:
            totals = Counter()
            for row in known:
                if row["arm"] == arm:
                    for phase in row["native_duration_purity"]["by_decision_start_phase"].values():
                        totals.update(phase)
            result["native_slot_purity"][arm] = dict(totals)
        result["native_slot_purity_definition"] = ("A matching slot has a recorded native word equal to its causal signed action. "
                                                     "Slots in pure windows also require every other slot in the same decision to match.")
    return result


def verify_rgb_observation(folder):
    raw = folder / "policy-trace.npz"
    spec = load(folder / "finished-game.json")
    require(spec["policy_observation"] == "playfield-rgb-stock-hud" and spec["policy_trace_sha256"] == sha(raw),
            "Held policy must use the signed original RGB camera whether or not control qualifies")
    with np.load(raw, allow_pickle=False) as trace:
        hud = trace["hud_rgb"]
        require(hud.dtype == np.uint8 and hud.shape == (len(trace["native_tick"]), *HUD_SHAPE)
                and len(hud) == spec["actions"] and np.all(np.diff(trace["camera_ns"]) > 0),
                "Missing, reordered or malformed same-original RGB HUD decisions")
        receipt = dict(policy_trace_sha256=sha(raw), hud_shape=list(hud.shape), dtype="uint8")
    if spec["outcome"] == "native_tick_cutoff":
        path = folder / "boundary-hud-rgb.npy"
        boundary = np.load(path, allow_pickle=False)
        require(spec["boundary_hud_rgb_sha256"] == sha(path) and boundary.shape == HUD_SHAPE
                and boundary.dtype == np.uint8, "The held original playable boundary must retain its exact next RGB")
        receipt["boundary_hud_rgb_sha256"] = sha(path)
    return receipt


def diagnose_duration(folder, outcome, *, count_slots=False):
    native, controls, applied = (table(folder / name) for name in ("native-input.csv", "controls.csv", "applied.csv"))
    _, words = slot_words(folder, native, "practice")
    end = outcome["final_native_tick"]
    phases = outcome["verified_playable_phase_witnesses"]
    preceding = phases.get("nonspell2_sub39", {})
    final = phases.get("normal_final_spell_id7", {})
    bounds = dict(first_preceding_tick=preceding.get("first_ordered_tick", end + 1),
                  last_preceding_tick=preceding.get("last_tick"),
                  first_active_native_tick=final.get("first_ordered_tick"),
                  last_active_native_tick=final.get("last_tick"))
    return native_phase_duration_purity(controls, applied, words[1], end, bounds, count_slots=count_slots)


def watch(study, models, registration_sha256, release_sha256, rgb=False, bomb_only=False):
    arms, seeds = (BOMB_ARMS, BOMB_SEEDS) if bomb_only else (RGB_ARMS, RGB_SEEDS) if rgb else (ARMS, SEEDS)
    rgb = rgb or bomb_only
    recorded, binding = bindings(study, models, registration_sha256=registration_sha256, release_sha256=release_sha256,
                                 seeds=seeds, horizon=HORIZON, arms=arms, expected_parent=sha(models[arms[0]]) if rgb else PARENT)
    if rgb:
        require(recorded["policy_observation"] == "playfield-rgb-stock-hud" and recorded["actor_sha256"] == RGB_ACTOR,
                "Paired RGB held registry did not bind the original stock-image transport")
    if bomb_only:
        require(recorded["primary_ordinal_delta_target"] == BOMB_ORDINAL_TARGET,
                "Bomb-only held registry changed its prospective phase-score target")
    train_name = "th07-letty-lingering-cold-rgb-train" if rgb else "th07-letty-lingering-cold-train"
    train = study.parent / train_name
    train_file = train / "registration.json"
    require(recorded["scene"] == LINGERING_COLD and recorded["native_rank"] == 1 and recorded["continues"] == 0
            and recorded["starting_power"] == 128 and recorded["original_sha256"] == GAME
            and [recorded["starting_spares"], recorded["starting_bombs"]] == [2, 3]
            and recorded["train_registration_sha256"] == sha(train_file),
            "Held gray roster changed its independently authenticated original scene")
    menu = frozen_menu(train, load(train_file))
    order = {row["seed"]: row for row in recorded["rows"]}
    expected = [(seed, arm) for seed in seeds for arm in order[seed]["order"]]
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
                if bomb_only:
                    failure = load(fault)
                    enrollment = order[seed]
                    require(failure["seed"] == seed and failure["arm"] == arm
                            and all(failure[key] == enrollment[key] for key in ("lane", "host")),
                            "Technical failure source differs from its paired original assignment")
                    raw_controls = folder / "controls.csv"
                    if raw_controls.is_file() and failure.get("evidence", {}).get(raw_controls.name) == sha(raw_controls):
                        row["sampled_requests_before_technical_failure"] = len(table(raw_controls))
                save(receipt, row)
            elif all((folder / name).is_file() for name in (*REQUIRED, "lingering-cold-original-menu.json")):
                finish = folder / "finished-game.json"
                if load(finish)["outcome"] == "practice_stage_clear" and not (folder / "practice-result-visual.json").is_file():
                    continue
                term = dict(order[seed], arm=arm)
                try:
                    match = verify_literal(folder, term, menu)
                    hud_evidence = verify_rgb_observation(folder) if rgb else None
                    forward = {"use_rgb_hud": True} if rgb else {}
                    row = verify(folder, models[arm], term, binding["registered_arm_sha256"][arm],
                                 expected_policy=binding["policies"][arm], **forward)
                    row.update(identity, ordinal=observed_ordinal(row), literal_menu_recomputed_iou=match)
                    if hud_evidence is not None:
                        row["original_hud_capture"] = hud_evidence
                        row["native_duration_purity"] = diagnose_duration(folder, row, count_slots=bomb_only)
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
                save(study / "independent-held-results.json",
                     summarize(rows, index, registration_sha256, release_sha256, arms=arms, seeds=seeds, rgb=rgb))
                return
            published = len(complete)
        time.sleep(8)
    raise TimeoutError("A registered Lingering Cold held original remained unresolved for four hours")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "parent", "candidate"):
        cli.add_argument(name, type=Path)
    cli.add_argument("registration_sha256")
    cli.add_argument("release_sha256")
    variant = cli.add_mutually_exclusive_group()
    variant.add_argument("--rgb", action="store_true")
    variant.add_argument("--bomb-only", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    if not (args.rgb or args.bomb_only):
        require(sha(args.parent) == PARENT, "The frozen original gray parent changed")
    names = BOMB_ARMS if args.bomb_only else RGB_ARMS if args.rgb else ARMS
    watch(args.study, dict(zip(names, (args.parent, args.candidate), strict=True)),
          args.registration_sha256, args.release_sha256, rgb=args.rgb, bomb_only=args.bomb_only)
