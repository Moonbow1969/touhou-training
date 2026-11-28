"""Independently score a registered paired TH07 retail Normal movement Game Start study."""

import argparse
from collections import Counter
import importlib.util
import hashlib
from functools import lru_cache
from pathlib import Path
from runpy import run_path
import sys
import time

import numpy as np
import torch

from scripts.audit_th07_movement_dwell import describe_dwell, dwell
from scripts.audit_th07_movement_fire import RELATIVE_TICKS, word_stats
from scripts.audit_th07_normal_letty_reach import features, match, related
from scripts.score_th07_held_practice import load, paired_comparison, save
from scripts.score_th07_nonspell2_held import arm_clear
from scripts.th07_retail_bank import direction
from scripts.th07_retail_fragment_intake import (
    FRAME, HEADS, OBSERVER, PARENT, camera_rows, digest_camera, forward, frame_pairs, require, sha, slot_words, table,
)


PROTOCOL = "e349dedb97e1252352c7f04897176af0e499cedae2850790bf09b50ae01f54d2"
CANDIDATE = "429d863f4a8e20d61616113aae44b7903e2008d3ec96f6dd33da8371a028009e"
SEEDS = (21751601, 21751602, 21751603, 21751604)
ARMS = ("parent", "movement")
PERSISTENCE_ARMS = ("parent", "persistence")
PERSISTENCE_SEEDS = (21751901, 21751902, 21751903, 21751904)
LOCOMOTION_ARMS = ("persistence", "ppo")
LOCOMOTION_SEEDS = (21752301, 21752302, 21752303, 21752304)
LOCOMOTION_MODELS = ("ac21f51ecda2763ae348a9f4f96c06d1159e19263ecbc75ea311d422f6472d15",
                    "96554773823ab3e8aa356e78f4244656840cbdccdf7acc0df02ce3b89ceeba64")
PARENT_LOCOMOTION_ARMS = ("parent", "ppo")
PARENT_LOCOMOTION_SEEDS = (21752501, 21752502, 21752503, 21752504)
PARENT_LOCOMOTION_CONFIRMATION_SEEDS = (21752601, 21752602, 21752603, 21752604)
PARENT_LOCOMOTION_MODELS = (PARENT, "467a72eb2c27ae94db52b71b1460f1109899378b1e8e4088a346af1c393db6e3")
PHASE_LOCOMOTION_SEEDS = (21753201, 21753202, 21753203, 21753204)
PHASE_LOCOMOTION_MODELS = (PARENT, "2823307dcc3516e8d924f3dafb05eb4743efc794cc8e2146e7ae77e34bc35b3c")
FOCUS_ARMS = ("parent", "focus")
FOCUS_SEEDS = (21770001, 21770002, 21770003, 21770004)


@lru_cache(maxsize=1)
def native_tools():
    replay_path = OBSERVER.parents[4] / "replays"
    sys.path.insert(0, str(replay_path))
    try:
        spec = importlib.util.spec_from_file_location("th07_official_saved_rpy", OBSERVER.parents[1] / "seal.py")
        decoder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(decoder)
    finally:
        sys.path.pop(0)
    audit = run_path(str(OBSERVER / "record_proof.py"))
    return decoder.source_info, audit["verify_archive"], audit["official_score"]


def physical(folder, registered, native, live, stage_ids, observed):
    spec = load(folder / "finished-game.json")
    require(all(spec[key] == value for key, value in registered.items()), "Finished original differs from its enrollment")
    first, last = native[0], native[-1]
    require((first["lives"], first["bombs"]) == (2, 3) and np.all(native["rank"] == 1)
            and np.all(native["shot"] == 0) and not np.any(native["continues"]) and tuple(stage_ids) == tuple(range(1, stage_ids[-1] + 1)),
            "The original did not maintain the enrolled rank, shot, stock, course or zero-Continue")
    ending = spec["outcome"] == "ending"
    receipt = dict(official_rpy_score_proof=None, original_ending_evidence=None)
    source_info, _, score_photo = native_tools()
    if ending:
        end_state = folder / "native-ending-state.txt"
        end_photo = folder / "native-ending.png"
        fields = dict(part.split("=") for part in end_state.read_text().split())
        require(fields["stage"] == "6" and fields["supervisor_state"] == "9" and fields["continues"] == "0"
                and fields["last_tick"] == str(spec["terminal_observed_tick"]) and end_photo.stat().st_size > 0
                and list(stage_ids) == list(range(1, 7)), "Unverified Stage 6 native ending state")
        receipt["original_ending_evidence"] = dict(native_state_sha256=sha(end_state), ending_photo_sha256=sha(end_photo))
        receipt["terminal_stock"] = [int(fields[key]) for key in ("lives", "bombs")]
    else:
        require(spec["outcome"] == "game-over" and last["retry"] > 0 and last["lives"] == 0 and last["misses"] >= 3
                and last["tick"] == spec["terminal_observed_tick"], "Missing genuine native zero-Continue game over")
        require((folder / "native-continue.png").stat().st_size > 0, "Missing original result image")
        for stage in stage_ids:
            rpy_words, snapshot, score = source_info(folder / "official-policy.rpy", int(stage))
            stage_file = folder / f"record-stage{stage}.bin"
            raw = stage_file.read_bytes()
            memory = np.frombuffer(raw, "<u2", offset=44)[::2]
            n = min(len(memory), len(rpy_words))
            require(n > 0 and abs(len(memory) - len(rpy_words)) <= 4 and np.array_equal(memory[:n], rpy_words[:n])
                    and np.array_equal(np.frombuffer(raw[:44], np.uint8)[32:40], snapshot[32:40]),
                    "Fresh original replay and independent native stage recording differ")
            require(all(int(rpy_words[tick]) & 247 == word for tick, word in observed[int(stage)].items() if tick < n),
                    "Live native words disagree with the original saved replay")
        proof = score_photo(folder, score, int(last["score"]) * 10)
        require(proof["score_confirmed"], "Original scored images and native replay score disagree")
        receipt["official_rpy_score_proof"] = proof
        receipt["terminal_stock"] = [int(last["lives"]), int(last["bombs"])]
    playable_2 = live[(live["stage"] == 2) & (live["retry"] == 0)]
    if len(playable_2):
        first2 = playable_2[0]
        receipt["playable_stage2_entry"] = dict(native_tick=int(first2["tick"]), spares=int(first2["lives"]), bombs=int(first2["bombs"]))
    else:
        receipt["playable_stage2_entry"] = None
    return dict(receipt, physical_endpoint_verified=True, outcome="ending" if ending else "game_over", ending=ending,
                stage2_reached=bool(len(playable_2)))


def cross_arm_parity(peer, camera, history, heads, *, peer_own):
    shared = peer(camera, history) if peer_own else peer(camera)
    require(all(torch.equal(a, b) for a, b in zip(heads[1:4], shared[1:4], strict=True)),
            "Original PPO changed a non-locomotion action logit on matched actual camera and history")
    return dict(checked_matched_original_cameras=len(camera), bit_identical_heads=["Focus", "Shoot", "Bomb"],
                max_movement_logit_delta=float((heads[0] - shared[0]).abs().max()),
                max_critic_delta=float((heads[4] - shared[4]).abs().max()))


def own_direction_forward(actor, frames, earlier, action, *, peer=None, peer_own=True):
    history = np.r_[4, action[:-1, 0]].astype("<i8")
    logp, values = [], []
    wrong_history_logp_delta = None
    peer_parity = None
    with torch.inference_mode():
        for start in range(0, len(action), 64):
            end = start + 64
            camera = frame_pairs(frames[start:end], earlier[start:end])
            previous = torch.from_numpy(history[start:end])
            heads = actor(camera, previous)
            require([tuple(head.shape) for head in heads] == [(len(camera), width) for width in (*HEADS, 1)],
                    "Previous movement actor output does not match the registered four heads and critic")
            choice = torch.from_numpy(action[start:end])
            chosen = [head.log_softmax(-1).gather(1, choice[:, j:j + 1]).squeeze(1) for j, head in enumerate(heads[:4])]
            logp.append(torch.stack(chosen, dim=1).numpy())
            values.append(heads[4][:, 0].numpy())
            if start == 0:
                alternate = actor(camera, (previous + 1) % HEADS[0])
                alternate_move = alternate[0].log_softmax(-1).gather(1, choice[:, :1]).squeeze(1)
                require(all(torch.equal(a, b) for a, b in zip(heads[1:], alternate[1:], strict=True)),
                        "Prior movement unexpectedly changed a frozen nonmovement head or the critic")
                wrong_history_logp_delta = float((chosen[0] - alternate_move).abs().max())
                if peer is not None:
                    peer_parity = cross_arm_parity(peer, camera, previous, heads, peer_own=peer_own)
    receipt = dict(
        initial_direction=4, dtype="int64", prior_direction_sha256=hashlib.sha256(history.tobytes()).hexdigest(),
        challenged_first_batch_movement_logp_difference=wrong_history_logp_delta,
        history_scope="Initial neutral. Subsequent values equal the previous own sampled movement, even across stage boundaries.",
    )
    if peer_parity is not None:
        receipt["other_arm_same_camera_history"] = peer_parity
    return np.concatenate(logp), np.concatenate(values), receipt


def policy_and_controls(native, folder, actor, observed, *, own_movement=False, peer=None, peer_own=True):
    control, applied = (table(folder / name) for name in ("controls.csv", "applied.csv"))
    with np.load(folder / "policy-trace.npz", allow_pickle=False) as raw:
        trace = {key: raw[key] for key in ("frames", "action", "logp", "value", "native_tick", "camera_ns")}
    frames, action = trace["frames"], trace["action"]
    require(frames.shape == (len(action), *FRAME) and frames.dtype == np.uint8 and action.shape == (len(frames), 4)
            and np.issubdtype(action.dtype, np.integer) and np.all((0 <= action) & (action < HEADS)), "Malformed original policy trace")
    states = camera_rows(native, control, applied, trace)
    move, focus, shot, bomb = action.T
    mask = np.array([16, 0, 32])[move // 3] | np.array([64, 0, 128])[move % 3] | 4 * focus | shot | 2 * bomb
    require(np.array_equal(mask, control["requested"]) and np.array_equal(mask, applied["requested_word"]),
            "Recorded original request differs from sampled logit heads")
    previous_frames = np.concatenate((frames[:1], frames[:-1]))
    targets = action.astype(np.int64, copy=False)
    if own_movement:
        actual_lp, actual_value, action_history = own_direction_forward(actor, frames, previous_frames, targets, peer=peer, peer_own=peer_own)
    else:
        actual_lp, actual_value = forward(actor, frames, previous_frames, targets)
        action_history = None
    lp, value = trace["logp"], trace["value"]
    require(lp.shape == actual_lp.shape and value.shape == actual_value.shape, "Missing policy probability evidence")
    lp_delta = float(np.max(np.abs(actual_lp - lp)))
    value_delta = float(np.max(np.abs(actual_value - value)))
    require(lp_delta <= 8e-4 and value_delta <= 3e-4, "Released actor does not reproduce its held original action probabilities")
    total, miss, exact, skipped, stale = 0, 0, 0, 0, 0
    movement_consumed, direction_slot_exact = np.zeros(len(action), dtype=bool), np.zeros(len(action), dtype=bool)
    for stage in np.unique(states["stage"]):
        use = np.flatnonzero(states["stage"] == stage)
        last = int(native["tick"][native["stage"] == stage].max())
        for ordinal, i in enumerate(use):
            t = int(states[i]["tick"])
            actual = [observed[stage].get(tick, -1) for tick in range(t + 1, min(t + 4, last) + 1)]
            require(len(actual) > 0, "A sampled action has no consumed original ticks")
            stale += int(mask[i] not in actual)
            miss += len(actual) - sum(word >= 0 for word in actual)
            if own_movement:
                consumed_directions = direction(np.asarray([word for word in actual if word >= 0], np.int64))
                movement_consumed[i] = bool(np.any(consumed_directions == move[i]))
                direction_slot_exact[i] = len(consumed_directions) == len(actual) and np.all(consumed_directions == move[i])
            jump = int(states[use[ordinal + 1]]["tick"]) - t if ordinal + 1 < len(use) else 4
            skipped += max(0, jump // 4 - 1)
            if len(actual) == 4:
                total += 1
                exact += int(actual == [int(mask[i])] * 4 and jump == 4)
    qualified = bool(total and exact / (total + skipped) >= .995 and not stale and not miss)
    evidence = dict(independent_control_qualified=qualified, decisions=len(action), native_slots_missing=miss,
                    full_four_tick_windows=total, pure_complete_windows=exact, skipped_decisions=skipped, whole_stale_decisions=stale,
                    maximum_absolute_behavior_logp_error=lp_delta, maximum_absolute_critic_error=value_delta)
    if peer is not None and not own_movement:
        with torch.inference_mode():
            count = min(64, len(frames))
            x = frame_pairs(frames[:count], previous_frames[:count])
            previous = torch.from_numpy(np.r_[4, targets[:count-1, 0]])
            evidence["other_arm_same_camera_history"] = cross_arm_parity(peer, x, previous, actor(x), peer_own=peer_own)
    if own_movement:
        evidence["own_movement_history"] = dict(action_history, history_from_other_decisions=len(action)-1,
            priors_consumed_on_some_native_slots=int(movement_consumed[:-1].sum()),
            priors_consumed_on_all_observed_native_slots=int(direction_slot_exact[:-1].sum()),
            strict_control_requires_history_alignment=bool(np.all(movement_consumed[:-1])))
        evidence["independent_control_qualified"] &= bool(np.all(movement_consumed[:-1]))
    return states, frames, action, evidence


def lifetime(native, live, states):
    stage_ranges, offsets = {}, {}
    for stage in np.unique(live["stage"]):
        stage_rows = live[live["stage"] == stage]
        first = int(stage_rows[0]["tick"])
        last = int(stage_rows[-1]["tick"])
        offsets[int(stage)] = sum(r["playable_native_ticks"] for r in stage_ranges.values()) - first
        stage_ranges[str(stage)] = dict(first_read_tick=first, final_observed_tick=last, playable_native_ticks=last - first)
    deaths, spends = [], []
    for field, events in (("misses", deaths), ("bombs_used", spends)):
        changes = np.diff(native[field])
        require(np.all(changes >= 0), "A persistent resource event count decreased across stages")
        for i in np.flatnonzero(changes):
            prior, event = native[i:i+2]
            stage, tick = int(event["stage"]), int(event["tick"])
            events.append(dict(stage=stage, tick=tick+offsets[stage], native_stage_tick=tick, amount=int(changes[i]),
                               prior_spares=int(prior["lives"]), prior_bombs=int(prior["bombs"]),
                               next_spares=int(event["lives"]), next_bombs=int(event["bombs"])))
    return dict(stage_ranges=stage_ranges, first_native_tick=0, stage1_native_ticks=stage_ranges["1"]["final_observed_tick"],
                stage1_playable_native_ticks=stage_ranges["1"]["playable_native_ticks"],
                playable_native_ticks=sum(row["playable_native_ticks"] for row in stage_ranges.values()),
                actual_deaths=sum(row["amount"] for row in deaths), death_events=deaths,
                stage1_deaths=sum(row["amount"] for row in deaths if row["stage"] == 1),
                native_bomb_units_spent=sum(row["amount"] for row in spends), native_bomb_spend_events=spends,
                stage1_native_bomb_units_spent=sum(row["amount"] for row in spends if row["stage"] == 1),
                first_camera_tick=int(states[0]["tick"]))


def segment(words, start, end):
    slots = [words.get(tick, -1) for tick in range(start + 1, end + 1)]
    if not slots or any(word < 0 for word in slots):
        return None, []
    moves = dwell(np.asarray(slots))
    return dict(word_stats(np.asarray(slots)), **describe_dwell(moves)), moves


def measurement(folder, lane, actor, templates, *, protocol_sha256=PROTOCOL, peer=None, peer_own=True):
    source = folder / "source-transfer.json"
    transfer = load(source)
    require(transfer["protocol_sha256"] == protocol_sha256 and all(transfer[k] == lane[k] for k in ("host", "seed", "arm")),
            "Transferred raw original is not the enrolled lane")
    require(all(sha(folder / name) == digest for name, digest in transfer["member_sha256"].items()), "Immutable source byte mismatch")
    disposition = load(folder / "disposition.json")
    require(all(disposition[k] == v for k, v in lane.items()), "Physical disposition differs from the frozen registration")
    result = dict(seed=lane["seed"], arm=lane["arm"], role="held", sha256=lane["sha256"],
                  protocol_sha256=protocol_sha256, source_transfer_sha256=sha(source), actual_gameplay=disposition["actual_gameplay"],
                  physical_endpoint_verified=False, qualified=False, native_disposition=disposition["status"])
    try:
        _, verify_archive, _ = native_tools()
        audit = verify_archive(folder)
        native = table(folder / "native-input.csv")
        live, words = slot_words(folder, native, "game_start")
        stage_ids = sorted(np.unique(native["stage"]).tolist())
        result["archive_sha256"] = audit["journal_sha256"]
        result.update(physical(folder, lane, native, live, stage_ids, words))
        result["end_stock"] = result["terminal_stock"]
    except (OSError, AssertionError, ValueError, KeyError, IndexError) as exc:
        result["endpoint_evidence_failure"] = type(exc).__name__
        return result
    try:
        states, frames, actions, controls = policy_and_controls(native, folder, actor, words, peer=peer, peer_own=peer_own,
                                                               own_movement=lane.get("action_history") == "own-movement")
        result.update(controls, **lifetime(native, live, states))
        qualification_path = folder / "verified.json"
        if qualification_path.is_file():
            verified = load(qualification_path)
            require(sha(qualification_path) == disposition["verified_sha256"]
                    and verified["archive"]["journal_sha256"] == result["archive_sha256"],
                    "Original hosting receipt differs from transferred journal")
            result["qualified"] = bool(verified["passed"] and controls["independent_control_qualified"])
        result["requested_bomb_decisions"] = int(actions[:, 3].sum())
        result["original_bomb_word_ticks"] = sum(int((word & 2) != 0) for stage in words.values()
                                                  for tick, word in stage.items() if tick > 0)
        one = np.flatnonzero(states["stage"] == 1)
        ticks = states["tick"][one]
        scores = match(features(frames[one]), templates)
        hits = related(scores, ticks)
        result["letty_name_witness"] = None
        end = result["stage1_native_ticks"]
        whole, _ = segment(words[1], int(ticks[0]), end)
        result["stage1_native_inputs"] = whole
        if lane.get("focus_ablation"):
            early, _ = segment(words[1], int(ticks[0]), min(1999, end))
            result["focus_early_native_inputs"] = early
        if lane.get("action_history") is not None:
            result["direction_diagnostics"] = {}
            for label, start, stop in (("whole_stage1", int(ticks[0]), end), ("stage1_from_tick4000", 3999, end)):
                measured, runs = segment(words[1], start, stop)
                result["direction_diagnostics"][label] = dict(native=measured, direction_runs=runs)
        result["after_visible_letty"] = None
        if len(hits):
            j = int(hits[0])
            indices = one[j:j+3]
            entry = states[indices[0]]
            start = int(entry["tick"])
            result["letty_name_witness"] = dict(native_tick=start, native_spares=int(entry["lives"]),
                                               native_bombs=int(entry["bombs"]), original_rows=[dict(
                                                   camera_index=int(i), native_tick=int(states[i]["tick"]),
                                                   score=float(scores[j+k]), camera_sha256=digest_camera(frames[i]))
                                                   for k, i in enumerate(indices)])
            after, runs = segment(words[1], start, min(start + RELATIVE_TICKS, end))
            result["after_visible_letty"] = after
            result["after_visible_letty_durations"] = runs
    except (OSError, AssertionError, ValueError, KeyError, IndexError) as exc:
        result["metric_evidence_failure"] = type(exc).__name__
    return result


def paired(rows, *, arms=ARMS, seeds=SEEDS):
    by_arm = {(row["seed"], row["arm"]): row for row in rows}
    continued = [seed for seed in seeds if all((seed, arm) in by_arm for arm in arms)]
    subjects = [dict(seed=seed, arms={arm: by_arm[seed, arm] for arm in arms}) for seed in continued]
    difference = {}
    for metric in ("stage1_native_ticks", "playable_native_ticks", "stage1_deaths", "stage1_native_bomb_units_spent"):
        values = [r["arms"][arms[1]][metric] - r["arms"][arms[0]][metric] for r in subjects if all(metric in a for a in r["arms"].values())]
        bootstrap = np.asarray(values)[np.random.default_rng(seeds[0] - 1).integers(0, len(values), (20000, len(values)))] if values else None
        difference[metric] = dict(matched_pairs=len(values), mean=float(np.mean(values)) if values else None,
                                  pair_bootstrap_95=np.quantile(bootstrap.mean(1), [.025, .975]).tolist() if values else None,
                                  per_seed=values)
    return dict(pairs=len(subjects), candidate_minus_parent=difference, paired_results=[dict(seed=r["seed"], arms={
        arm: {key: row.get(key) for key in ("stage2_reached", "ending", "stage1_native_ticks", "terminal_stock",
                                          "native_bomb_units_spent", "letty_name_witness")} for arm, row in r["arms"].items()}) for r in subjects])


def outline_direction_scope(entries):
    slots = Counter()
    runs = []
    for entry in entries:
        if not entry["native"]:
            continue
        slots.update({key: entry["native"][key] for key in (
            "native_words", "adjacent_words", "direction_changes", "movement", "shooting", "focus")})
        runs.extend(entry["direction_runs"])
    return dict(slot_counts=dict(slots), native_dwell=describe_dwell(runs))


def summary(rows, index, human_audit, *, arms=ARMS, seeds=SEEDS, protocol_sha256=PROTOCOL):
    known = [r for r in rows if r["physical_endpoint_verified"]]
    complete = [dict(r, first_loss_elapsed_ticks=r["death_events"][0]["tick"] if r["death_events"] else None)
                for r in known if "playable_native_ticks" in r and "requested_bomb_decisions" in r]
    outcomes, mechanisms = {}, {}
    for arm in arms:
        group = [row for row in known if row["arm"] == arm]
        measured = [row for row in complete if row["arm"] == arm]
        by_scope = {}
        for goal in ("stage2_reached", "ending"):
            verified = sum(row[goal] for row in group)
            by_scope[goal] = dict(assigned=len(seeds), known_endpoints=len(group),
                                  exact_known_endpoint_fraction=arm_clear(verified, len(group)),
                                  counts_with_unknowns_bounds=[verified, verified + len(seeds) - len(group)])
        outcomes[arm] = dict(by_scope, terminus_counts=dict(Counter(row["outcome"] for row in group)),
                             final_stocks=dict(Counter(str(row["terminal_stock"]) for row in group)),
                             playable_native_ticks=sum(row["playable_native_ticks"] for row in measured),
                             stage1_native_ticks=sum(row["stage1_native_ticks"] for row in measured),
                             actual_deaths=sum(row["actual_deaths"] for row in measured),
                             actual_bombs=sum(row["native_bomb_units_spent"] for row in measured))
        aligned = [r for r in measured if r["after_visible_letty"]]
        totals = Counter()
        for row in aligned:
            totals.update({key: row["after_visible_letty"][key] for key in (
                "shooting", "focus", "movement", "native_words", "direction_changes", "adjacent_words")})
        mechanisms[arm] = dict(verified_on_camera_letty_name=sum(bool(r["letty_name_witness"]) for r in measured),
                               aligned_native_word_totals=dict(totals),
                               short_dwell=describe_dwell([pair for row in aligned for pair in row["after_visible_letty_durations"]]))
        if arms != ARMS:
            diagnostics = [row["direction_diagnostics"] for row in measured if "direction_diagnostics" in row]
            mechanisms[arm]["stage1_direction_diagnostics"] = {
                phase: outline_direction_scope([entry[phase] for entry in diagnostics])
                for phase in ("whole_stage1", "stage1_from_tick4000")
            }
            if arm in ("persistence", "ppo"):
                mechanisms[arm]["independent_previous_own_direction"] = [dict(seed=r["seed"], **r["own_movement_history"])
                                                                        for r in measured if "own_movement_history" in r]
    return dict(role="held", protocol_sha256=protocol_sha256, index_sha256=sha(index), original_dispositions=len(rows),
                physical_endpoints=len(known), complete_resource_exposures=len(complete), strict_originals=sum(r["qualified"] for r in known),
                unknown_originals=[f"{r['seed']}-{r['arm']}" for r in rows if not r["physical_endpoint_verified"]],
                arm_assigned_outcome_bounds=outcomes, original_complete_pairs=paired(known, arms=arms, seeds=seeds),
                strict_paired_sensitivity=paired([r for r in known if r["qualified"]], arms=arms, seeds=seeds),
                native_resource_match=paired_comparison(complete, registered_seeds=seeds, bootstrap_seed=seeds[0]-1, arms=arms),
                native_switch_and_dwell=mechanisms,
                matching_train_human_mechanism_reference=dict(original_audit_sha256=sha(human_audit),
                    first_384_after_original_Letty=load(human_audit)["human_native_phase_counts"]["name_entry_first_384_ticks"]),
                caveat=("An absent Letty glyph leaves entry unknown. Matched starts share controller seed and host, with uncontrolled "
                        "original RNG. Complete physical outcome, strict control, and visible-boss subsets have separate denominators."))


def watch(study, parent, candidate, calibration, train_audit, *, persistence_protocol=None, locomotion_protocol=None,
          parent_locomotion_protocol=None, phase_locomotion_protocol=None, focus_protocol=None):
    torch.set_num_threads(1)
    plan_path = study / "protocol.json"
    ppo_protocol = phase_locomotion_protocol or parent_locomotion_protocol or locomotion_protocol
    protocol_sha256 = focus_protocol or ppo_protocol or persistence_protocol or PROTOCOL
    require(sha(plan_path) == protocol_sha256, "Original held pilot fingerprint changed")
    plan = load(plan_path)
    if focus_protocol is not None:
        arms, seeds = FOCUS_ARMS, FOCUS_SEEDS
        candidate_digests = {assets["record/policies/focus.ts"] for assets in plan["host_asset_sha256"].values()}
        require(len(candidate_digests) == 1 and plan["parent_sha256"] == PARENT
                and all(assets["record/policies/parent.ts"] == PARENT
                        for assets in plan["host_asset_sha256"].values()), "Enrolled Focus-only actors differ by host")
        digests = (PARENT, candidate_digests.pop())
    elif ppo_protocol is not None:
        if phase_locomotion_protocol is not None:
            arms, seeds, digests = PARENT_LOCOMOTION_ARMS, PHASE_LOCOMOTION_SEEDS, PHASE_LOCOMOTION_MODELS
        elif parent_locomotion_protocol is not None:
            arms, seeds, digests = PARENT_LOCOMOTION_ARMS, PARENT_LOCOMOTION_SEEDS, PARENT_LOCOMOTION_MODELS
            if plan.get("independent_confirmation"):
                seeds = PARENT_LOCOMOTION_CONFIRMATION_SEEDS
        else:
            arms, seeds, digests = LOCOMOTION_ARMS, LOCOMOTION_SEEDS, LOCOMOTION_MODELS
        require(all(assets[f"record/policies/{arm}.ts"] == digest
                    for assets in plan["host_asset_sha256"].values()
                    for arm, digest in zip(arms, digests, strict=True)), "Original enrolled host model differs")
    else:
        arms, seeds = (ARMS, SEEDS) if persistence_protocol is None else (PERSISTENCE_ARMS, PERSISTENCE_SEEDS)
        digests = (PARENT, CANDIDATE if persistence_protocol is None else plan["persistence"])
        require(all(plan[arm] == digest for arm, digest in zip(arms, digests, strict=True)), "Registered parent identity differs")
    expected = dict(zip(arms, digests, strict=True))
    require((sha(parent), sha(candidate)) == digests, "Held original model differs from the registered actor")
    roster = plan["lanes"]
    require({(row["seed"], row["arm"]) for row in roster} == {(s, a) for s in seeds for a in arms}
            and len(roster) == 8 and all(row["role"] == "held" and row["sha256"] == expected[row["arm"]]
                                         for row in roster), "Held roster incomplete")
    if ppo_protocol is not None or persistence_protocol is not None:
        require(all(row["budget_ms"] == 1500 and row["action_history"] == ("own-movement" if row["arm"] != "parent" else "none")
                    for row in roster), "Held persistence worker semantics differ from the fixed original protocol")
    if focus_protocol is not None:
        require(all(row["budget_ms"] == 1500 and row["action_history"] == "none" and row["focus_ablation"] is True
                    for row in roster), "Enrolled Focus-only input protocol differs")
    template_path = calibration / "original-letty-camera-template.npz"
    require(sha(template_path) == load(calibration / "camera-template-calibration.json")["template_sha256"], "Frozen original glyph changed")
    with np.load(template_path, allow_pickle=False) as t:
        templates = t["name"], t["tail"]
    actors = {arm: torch.jit.load(str(path), map_location="cpu").eval() for arm, path in zip(arms, (parent, candidate), strict=True)}
    other = dict(zip(arms, reversed(arms), strict=True)) if ppo_protocol is not None else {}
    output = study / "independent-intake"
    output.mkdir(exist_ok=True)
    began = time.monotonic()
    while time.monotonic() - began < 4 * 3600:
        seen, missing, receipts = [], [], []
        for lane in roster:
            case = f"{lane['seed']}-{lane['arm']}"
            raw = study / "raw" / case
            path = output / f"{case}.json"
            if not path.is_file() and (raw / "source-transfer.json").exists():
                peer_arm = other.get(lane["arm"])
                row = measurement(raw, lane, actors[lane["arm"]], templates, protocol_sha256=protocol_sha256,
                                  peer=actors.get(peer_arm), peer_own=peer_arm != "parent")
                save(path, row)
                print(case, row.get("outcome"), row.get("stage1_native_ticks"), row.get("qualified"), flush=True)
            if path.is_file():
                row = load(path)
                require(row["protocol_sha256"] == protocol_sha256
                        and row["source_transfer_sha256"] == sha(raw / "source-transfer.json"), "Original transfer changed after scoring")
                seen.append(row)
                receipts.append(dict(file=path.name, sha256=sha(path)))
            else:
                missing.append(case)
        index = output / "index.json"
        save(index, dict(role="held", protocol_sha256=protocol_sha256, complete=not missing, known=len(seen), rows=receipts, missing=missing))
        if not missing:
            save(study / "independent-results.json", summary(seen, index, train_audit, arms=arms, seeds=seeds, protocol_sha256=protocol_sha256))
            return
        time.sleep(8)
    raise TimeoutError("At least one original registered slot did not dispose within four hours")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "parent", "candidate", "calibration", "train_audit"):
        parser.add_argument(name, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--persistence-protocol", help="Exact SHA-256 from the prospectively published persistence roster")
    modes.add_argument("--locomotion-protocol", help="Exact SHA-256 from the published locomotion PPO roster")
    modes.add_argument("--parent-locomotion-protocol", help="Exact SHA-256 from the published original-parent PPO roster")
    modes.add_argument("--phase-locomotion-protocol", help="Exact SHA-256 from the published phase-weighted Game Start roster")
    modes.add_argument("--focus-protocol", help="Exact SHA-256 from the published Focus-only Game Start roster")
    watch(**vars(parser.parse_args()))
