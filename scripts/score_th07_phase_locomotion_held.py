"""Independently pool the frozen two-host full-Letty phase PPO practice holdout."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from scripts.score_th07_held_practice import load, native_phase_duration_purity, observed_practice, paired_comparison, save
from scripts.score_th07_letty_full_horizon import PHASE_ORDER, REQUIRED, SCENARIOS, phase_timeline
from scripts.score_th07_nonspell2_held import arm_clear
from scripts.score_th07_stage1_movement_native import cross_arm_parity, own_direction_forward
from scripts.th07_retail_bank import direction
from scripts.th07_retail_fragment_intake import (
    DATA, FRAME, GAME, HEADS, PARENT, camera_rows, forward, frame_pairs, playable_boundary, require, sha, slot_words, table,
)


ARMS = ("parent", "phase-locomotion-ppo")
SEEDS = tuple(range(21753101, 21753109))
PPO = "2823307dcc3516e8d924f3dafb05eb4743efc794cc8e2146e7ae77e34bc35b3c"
FIT = "3cda16460399beacceefd2d6b1dd485c2375f0833cb795001d1de192f0a17d0e"
BOOK = {
    "gamer": ("ef62ee811c1b6fdcde55f8edd54c0b6cbc76ea68e2cf16461f7f1fe3d2291cb7",
              "c229632d03b3a0177b58ab081a6ba7d9fea2e71a94e684636b8f935c88fbcedb", ARMS[1], SEEDS[1::2], "previous_move"),
    "Momentum": ("44ed044295be4e3ce508e4691e060625bbe423cacdf2c866208cf92afcda1c37",
                 "df3df1ddadebe61a9d0e017d2eb6eb1b2461e099c12f180c68e906010666ecc9", "movement-ppo", SEEDS[::2], "previous_direction"),
}
HORIZON = 15000
IDENTITY_FIELDS = ("seed", "role", "arm", "host", "lane", "scenario", "decision_cap", "initial_spares", "initial_bombs")


def roster(study):
    assignments, bindings = [], {}
    for host, (registration_sha, binding_sha, alt, seeds, history_field) in BOOK.items():
        directory = study / host
        registration = directory / "paired-registration.json"
        release = directory / "released-binding.json"
        require(sha(registration) == registration_sha and sha(release) == binding_sha, "Original host preregistration changed")
        plan, bind = load(registration), load(release)
        members = {"parent": PARENT, alt: PPO}
        require(plan["role"] == "held" and bind["released"] is True and bind["paired_registration_sha256"] == registration_sha
                and bind.get("fit_sha256", bind.get("learner_report_sha256")) == FIT and bind["hit_target_kl"] is True
                and bind["movement_kl"] >= .004 and bind["policies"] == members
                and tuple(sorted(r["seed"] for r in plan["rows"])) == tuple(seeds)
                and plan.get("game_sha256", plan.get("engine_sha256")) == GAME,
                "Held original policy, trained model or stock roster changed")
        arm_rows = {}
        for arm, digest in members.items():
            source = directory / f"arm-{arm}.json"
            expected = bind["registered_arm_sha256"][arm]
            document = load(source)
            require(sha(source) == expected and document["policy_sha256"] == digest
                    and document["role"] == "held" and document.get("paired_registration_sha256", document.get("paired_sha256")) == registration_sha
                    and all(r["arm"] == arm for r in document["rows"])
                    and tuple(sorted(r["seed"] for r in document["rows"])) == tuple(seeds), "Exact physical arm did not match signed source")
            arm_rows[arm] = ({r["seed"]: r for r in document["rows"]}, expected)
        for row in plan["rows"]:
            require(row["role"] == "held" and sorted(row["order"]) == sorted(members) and row["decision_cap"] * 4 == HORIZON
                    and (row["initial_spares"], row["initial_bombs"]) == SCENARIOS[row["scenario"]]
                    and row.get("starting_power", 128) == 128, "Unexpected original paired stock/duration")
            for arm in row["order"]:
                by_seed, arm_sha = arm_rows[arm]
                issued = by_seed[row["seed"]]
                require(all(issued[k] == v for k, v in row.items()), "A physical held field changed in the released arm")
                assignments.append((directory, issued, arm_sha, members[arm], history_field))
        bindings[host] = dict(registration_sha256=registration_sha, release_sha256=binding_sha,
                              registered_arm_sha256=bind["registered_arm_sha256"], enrolled_pairs=len(seeds))
    return assignments, bindings


def power_evidence(raw, planned):
    if planned["host"] == "Momentum":
        path = raw / "opening-resources.csv"
        values = table(path)
        names = values.dtype.names
        field = next((k for k in names if k in ("power", "native_power", "initial_power", "starting_power")), None)
        require(field is not None and len(values) > 0 and int(values[0][field]) == 128
                and tuple(int(values[0][k]) for k in ("tick", "stage", "rank", "spares", "bombs", "continues"))
                == (1, 1, 1, planned["initial_spares"], planned["initial_bombs"], 0),
                "Original Momentum start lacks its witnessed native Power 128")
        return dict(kind="native_opening_register", original_sha256=sha(path), native_power=128)
    else:
        reference = raw.parents[3] / "th07-letty-phase-stock-train/raw/21752902"
        pinned = reference / "practice-power-stock-proof.json"
        require(sha(pinned) == "cbf92271b74e45cb2a13b9be56c5991344c1dcb276af06fa26fa49c34aa198b3",
                "Original Power 128 optical templates changed")
        proof = load(pinned)
        checks = {}
        for label in ("menu_original", "opening_original"):
            specimen = proof[label]
            name, box = specimen["file"], tuple(specimen["roi"])
            require(sha(reference / name) == specimen["file_sha256"], "Frozen native HUD witness no longer matches")
            with Image.open(reference / name) as old, Image.open(raw / name) as new:
                expected, observed = (np.asarray(im.convert("RGB").crop(box)).min(axis=2) > 210 for im in (old, new))
            iou = float((expected & observed).sum()) / max(1, (expected | observed).sum())
            require(iou >= .92, "Current original menu and HUD glyphs do not show Power 128")
            checks[label] = dict(original_sha256=sha(raw/name), iou=iou)
        return dict(kind="original_menu_and_camera", reference_sha256=sha(pinned), measured=checks)


def posture(raw, actor, peer, history_field, own, physical):
    native, controls, applied = (table(raw / name) for name in ("native-input.csv", "controls.csv", "applied.csv"))
    trace_path = raw / "policy-trace.npz"
    with np.load(trace_path, allow_pickle=False) as source:
        trace = {key: source[key] for key in ("frames", "action", "logp", "value", "native_tick", "camera_ns", history_field)}
        before = source["predecessor_frame"] if "predecessor_frame" in source else trace["frames"][0]
    frames, action, prior = (trace[key] for key in ("frames", "action", history_field))
    require(prior.dtype == np.int64 and action.shape == (len(prior), 4) and len(prior) > 0
            and frames.shape == (len(prior), *FRAME) and frames.dtype == np.uint8
            and np.issubdtype(action.dtype, np.integer) and np.all((0 <= action) & (action < HEADS))
            and np.array_equal(prior, np.r_[4, action[:-1, 0]]), "Original per-camera H1 does not reconstruct from previous own sampled direction")
    states = camera_rows(native, controls, applied, trace)
    move, focus, shot, bomb = action.T
    requested = np.array([16, 0, 32])[move // 3] | np.array([64, 0, 128])[move % 3] | 4 * focus | shot | 2 * bomb
    require(np.array_equal(requested, controls["requested"]) and np.array_equal(requested, applied["requested_word"]),
            "Original key request differs from sampled four-head controls")
    older = np.concatenate((before[None], frames[:-1]))
    target = action.astype(np.int64, copy=False)
    if own:
        logp, value, history = own_direction_forward(actor, frames, older, target, peer=peer, peer_own=False)
        parity = history["other_arm_same_camera_history"]
    else:
        logp, value = forward(actor, frames, older, target)
        history = None
        with torch.inference_mode():
            camera = frame_pairs(frames[:64], older[:64])
            parity = cross_arm_parity(peer, camera, torch.from_numpy(prior[:64]), actor(camera), peer_own=True)
    delta = float(np.max(np.abs(logp - trace["logp"])))
    critic = float(np.max(np.abs(value - trace["value"])))
    require(delta < 8e-4 and critic < 3e-4, "Challenged policy did not reproduce its real original logp/critic outputs")
    _, source = slot_words(raw, native, "practice")
    end = physical["final_native_tick"]
    durations = native_phase_duration_purity(controls, applied, source[1], end,
        dict(first_preceding_tick=end+1, last_preceding_tick=None, first_active_native_tick=None, last_active_native_tick=None), count_slots=True)
    buckets = Counter()
    for phase in durations["by_decision_start_phase"].values():
        buckets.update(phase)
    prior_exact = 0
    for i, (start, stop) in enumerate(zip(states["tick"][:-1], states["tick"][1:], strict=True)):
        actual = [source[1].get(tick, -1) for tick in range(int(start)+1, int(stop)+1)]
        prior_exact += bool(actual and min(actual) >= 0 and np.all(direction(np.asarray(actual)) == prior[i+1]))
    cutoff = None
    if physical["outcome"] == "native_tick_cutoff":
        endpoint = load(raw / "finished-game.json")
        _, boundary, recorded = playable_boundary(raw, native, endpoint)
        with torch.inference_mode():
            x = frame_pairs(boundary[None], frames[-1:])
            value_next = actor(x, torch.tensor([int(move[-1])]))[4] if own else actor(x)[4]
            cutoff = abs(float(value_next.item()) - float(recorded))
        require(cutoff < 3e-4, "True live cutoff did not re-forward the last own direction into boundary critic")
    return dict(policy_trace_sha256=sha(trace_path), camera_logp_max_absolute_error=delta, camera_critic_max_absolute_error=critic,
                boundary_critic_max_absolute_error=cutoff, checked_camera_decisions=len(prior),
                observed_previous_direction_field=history_field, policy_uses_own_direction=own,
                control_history=history, matched_camera_head_parity=parity, prior_direction_all_consumed=prior_exact,
                previous_decisions_with_known_target=len(prior)-1, native_input_purity=dict(buckets),
                full_duration_pure=durations["first_nonpure_native_window"] is None,
                first_nonpure_native_window=durations["first_nonpure_native_window"])


def verify(raw, planned, registration_sha, checkpoint, actors, history_field):
    finished = raw / "finished-game.json"
    ending = load(finished)
    require(all(ending[key] == planned[key] for key in IDENTITY_FIELDS)
            and ending["sha256"] == ending["policy_sha256"] == checkpoint
            and ending["registration_sha256"] == registration_sha, "Finished practice original does not belong to its signed held arm")
    stock = SCENARIOS[planned["scenario"]]
    physical = observed_practice(raw, ending, horizon=HORIZON, expected_stock=stock)
    try:
        details = dict(phase_timeline(raw, physical, planned["scenario"]), phase_scope_verified=True)
    except ValueError as exc:
        if str(exc) != "The initial playable native original is missing current/previous record slots":
            raise
        native = table(raw / "native-input.csv")
        _, words = slot_words(raw, native, "practice")
        incomplete = [t for t in range(1, min(120, physical["final_native_tick"])+1) if t not in words[1]]
        require(incomplete, "Independent initial native slot failure is unexplained")
        details = dict(phase_scope_verified=False, phase_missing_initial_native_slots=incomplete,
                       independently_confirmed_phase_prefix=None)
    own = checkpoint == PPO
    result = dict(role="held", seed=planned["seed"], arm=ARMS[int(own)], source_arm=planned["arm"], host=planned["host"],
                  lane=planned["lane"], scenario=planned["scenario"], initial_stock=list(stock),
                  policy_sha256=checkpoint, arm_registration_sha256=registration_sha, **physical, **details)
    result["qualified"] = False
    phases = details["independently_confirmed_phase_prefix"]
    result["independently_verified_phases_reached"] = len(phases) if phases is not None else None
    result["ordinal_including_verified_practice_clear"] = len(phases) + int(physical["outcome"] == "practice_stage_clear") if phases is not None else None
    try:
        result["power_128_evidence"] = power_evidence(raw, planned)
        result["actor_replay"] = posture(raw, actors[int(own)], actors[int(not own)], history_field, own, physical)
        result["qualified"] = (result["phase_scope_verified"] and physical["first_nonexact_window"] is None
                               and result["actor_replay"]["prior_direction_all_consumed"] == physical["sampled_actions"] - 1)
    except (ValueError, OSError, KeyError, AssertionError) as exc:
        result["control_validation_error"] = type(exc).__name__
        print("CONTROL EVIDENCE", planned["seed"], planned["arm"], str(exc), flush=True)
    return result


def compare(rows, seeds):
    known = [r for r in rows if r["physical_endpoint_verified"] and r["seed"] in seeds]
    rank = {(r["seed"], r["arm"]): r for r in known}
    pairs = [seed for seed in seeds if all((seed, arm) in rank for arm in ARMS)]
    per_arm, estimates = {}, {}
    for arm in ARMS:
        sample = [r for r in known if r["arm"] == arm]
        clear = sum(r["outcome"] == "practice_stage_clear" for r in sample)
        phased = [r for r in sample if r["independently_confirmed_phase_prefix"] is not None]
        coverage = {key: sum(key in r["independently_confirmed_phase_prefix"] for r in phased) for key in PHASE_ORDER}
        per_arm[arm] = dict(known=len(sample), assigned=len(seeds), verified_practice_clears=arm_clear(clear, len(sample)),
                            practice_clears_all_assigned_bounds=[clear, clear + len(seeds) - len(sample)],
                            phase_scope_known=len(phased), phase_reach=coverage,
                            phase_reach_all_assigned_bounds={k: [n, n+len(seeds)-len(phased)] for k, n in coverage.items()},
                            outcomes=dict(Counter(r["outcome"] for r in sample)),
                            final_stocks=dict(Counter(str(r["end_stock"]) for r in sample)))
    for label, transform in (("ordinal", lambda r: r["ordinal_including_verified_practice_clear"]),
                             ("practice_clear", lambda r: int(r["outcome"] == "practice_stage_clear"))):
        eligible = [seed for seed in pairs if all(transform(rank[seed, arm]) is not None for arm in ARMS)]
        values = np.array([transform(rank[seed, ARMS[1]])-transform(rank[seed, ARMS[0]]) for seed in eligible])
        draws = np.random.default_rng(21753100).integers(0, len(values), (20000, len(values))) if len(values) else None
        estimates[label] = dict(paired_seeds=eligible, deltas=values.tolist(), mean=float(values.mean()) if len(values) else None,
                                paired_95=np.quantile(values[draws].mean(1), [.025, .975]).tolist() if len(values) else None)
    return dict(per_arm=per_arm, complete_pairs=pairs, candidate_minus_parent=estimates)


def summarize(rows, index, bindings):
    known = [r for r in rows if r["physical_endpoint_verified"]]
    strict = [r for r in known if r["qualified"]]
    pure = [r for r in known if r.get("actor_replay", {}).get("full_duration_pure")]
    cohorts = sorted({r["scenario"] for r in rows})
    return dict(role="held", study_scope="TH07 Normal full Letty Nonspell1 practice, original Power 128 and allocated resources",
                protocol_by_host=bindings, policy_sha256=dict(zip(ARMS, (PARENT, PPO), strict=True)), intake_index_sha256=sha(index),
                original_assignments=len(rows), physical_endpoints=len(known), registered_threshold_qualified=len(strict),
                all_duration_pure_sources=len(pure), unknown_slots=[f"{r['seed']}-{r['arm']}" for r in rows if not r["physical_endpoint_verified"]],
                pooled_all_verified=compare(rows, SEEDS), strict_timing_sensitivity=compare(strict, SEEDS),
                full_duration_sensitivity=compare(pure, SEEDS),
                by_stock={stock: compare([r for r in rows if r["scenario"] == stock], sorted({r["seed"] for r in rows if r["scenario"] == stock})) for stock in cohorts},
                paired_native_resource_events=paired_comparison(known, registered_seeds=SEEDS, bootstrap_seed=21753100, arms=ARMS),
                ordinal_definition="One point per chronologically verified original Letty phase, plus one for the verified original practice tally. Range 0 to 5.",
                inference="Counts use true original practice ends. Native RNG is uncontrolled. Unknowns remain bounded on the assigned denominator. This is a practice segment.")


def watch(study, parent, candidate):
    require(sha(parent) == PARENT and sha(candidate) == PPO, "Qualified original held actor fingerprint changed")
    torch.set_num_threads(1)
    assignments, bindings = roster(study)
    models = [torch.jit.load(str(path), map_location="cpu").eval() for path in (parent, candidate)]
    output = study / "independent-intake"
    output.mkdir(exist_ok=True)
    complete = {}
    published = -1
    start = time.monotonic()
    while time.monotonic() - start < 4 * 3600:
        for host_dir, planned, arm_sha, policy, history in assignments:
            suffix = f"{planned['seed']}-{planned['arm']}"
            if suffix in complete:
                continue
            raw = host_dir / "raw" / suffix
            target = output / f"{suffix}.json"
            pending_power = ("opening-resources.csv",) if planned["host"] == "Momentum" else ("configured-practice.png", "full-opening.png")
            base = dict(seed=planned["seed"], arm=ARMS[int(policy == PPO)], source_arm=planned["arm"], scenario=planned["scenario"],
                        host=planned["host"], role="held", arm_registration_sha256=arm_sha)
            fault = raw / "attempt-failed.json"
            if target.is_file():
                row = load(target)
            elif fault.is_file():
                row = dict(base, qualified=False, physical_endpoint_verified=False, source_failure_sha256=sha(fault))
                save(target, row)
            elif all((raw / name).is_file() for name in (*REQUIRED, *pending_power)):
                end = load(raw / "finished-game.json")
                if end["outcome"] == "practice_stage_clear" and not (raw / "practice-result-visual.json").is_file():
                    continue
                try:
                    row = verify(raw, planned, arm_sha, policy, models, history)
                except (OSError, ValueError, KeyError, AssertionError) as exc:
                    row = dict(base, qualified=False, physical_endpoint_verified=False,
                               source_end_sha256=sha(raw / "finished-game.json"), validation_error_kind=type(exc).__name__)
                    print("PHYSICAL EVIDENCE", planned["seed"], planned["arm"], str(exc), flush=True)
                save(target, row)
            else:
                continue
            require(all(row[key] == value for key, value in base.items()), "Independent held source no longer binds its enrolled arm")
            complete[suffix] = row
            print(json.dumps({key: row.get(key) for key in ("seed", "arm", "qualified", "outcome", "ordinal_including_verified_practice_clear")}), flush=True)
        if published != len(complete):
            names = [f"{planned['seed']}-{planned['arm']}" for _, planned, _, _, _ in assignments]
            missing = [name for name in names if name not in complete]
            index = output / "index.json"
            rows = [complete[name] for name in names if name in complete]
            save(index, dict(role="held", complete=not missing, missing=missing, original_dispositions=len(rows),
                             known_originals=sum(r["physical_endpoint_verified"] for r in rows),
                             rows=[dict(file=name+".json", sha256=sha(output/(name+".json"))) for name in names if name in complete]))
            if not missing:
                save(study / "independent-pooled-results.json", summarize(rows, index, bindings))
                return
            published = len(complete)
        time.sleep(8)
    raise TimeoutError("At least one registered original practice slot did not resolve")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "parent", "candidate"):
        cli.add_argument(name, type=Path)
    watch(**vars(cli.parse_args()))
