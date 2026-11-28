"""Measure archived movement dwell and calibrated lateral motion before a TH07 pilot."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.audit_th07_movement_fire import HUMAN_INDEX, RELATIVE_TICKS, TRAIN_AUTHORS
from scripts.audit_th07_normal_letty_reach import load, write
from scripts.th07_retail_bank import direction, training_stages
from scripts.th07_retail_fragment_intake import PARENT, frame_pairs, require, sha, slot_words, table


def dwell(words):
    move = direction(words)
    cuts = np.r_[0, np.flatnonzero(np.diff(move)) + 1, len(move)]
    return [(int(move[start]), int(stop - start)) for start, stop in zip(cuts[:-1], cuts[1:], strict=True)]


def describe_dwell(runs):
    groups = {"moving": [n for action, n in runs if action != 4], "neutral": [n for action, n in runs if action == 4]}
    return {name: dict(physical_dwell_runs=len(group), duration_ticks_q10_median_q90=np.quantile(group, [.1, .5, .9]).tolist(),
                       run_shares_of_one_decision_or_less=float(np.mean(np.asarray(group) <= 4))) if group else None
            for name, group in groups.items()}


def locator(actor, batches):
    predictions = []
    with torch.inference_mode():
        for x in batches:
            spatial = actor.camera.spatial(x)
            loc = F.conv2d(spatial, actor.camera.player.weight, actor.camera.player.bias)
            cells = loc.flatten(1).argmax(1).numpy()
            predictions.extend(8 * (cells % 48) + 4)
    return np.asarray(predictions)


def motion(ticks, x):
    correct_cadence = np.diff(ticks) == 4
    return np.diff(x)[correct_cadence]


def describe_lateral(rows):
    x = np.concatenate([r[0] for r in rows])
    dx = np.concatenate([r[1] for r in rows])
    return dict(cameras=len(x), exact_four_tick_pairs=len(dx), x_q10_median_q90=np.quantile(x, [.1, .5, .9]).tolist(),
                absolute_distance_from_playfield_center_median=float(np.median(np.abs(x - 192))),
                absolute_dx_4_ticks_q50_q90=np.quantile(np.abs(dx), [.5, .9]).tolist(),
                fraction_dx_at_least_8px=float(np.mean(np.abs(dx) >= 8)))


def run(study, archives, credits, audit_path, actor_path, output):
    torch.set_num_threads(2)
    src = load(audit_path)
    require(src["role"] == "train" and sha(actor_path) == src["normal_parent_policy_sha256"] == PARENT,
            "Expected the signed TRAIN route audit and frozen original parent")
    first_name = {r["source_id"]: r["sampled_native_letty_name_entry"] for r in src["human_rows"]}
    require(tuple(sorted(first_name)) == TRAIN_AUTHORS, "Unexpected replay author")
    actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
    expert_native, expert_camera, policy_camera, expert_dwell, policy_dwell = [], [], [], [], []
    x_error, dx_error, per_expert, per_policy = [], [], [], []
    for part in training_stages(study, archives, HUMAN_INDEX, stage_number=1, optimizer_cap=False):
        first = first_name[part.source_id]
        ix = (part.native_tick >= first) & (part.native_tick <= first + RELATIVE_TICKS)
        ticks = part.native_tick[ix]
        x = part.xy[ix, 0]
        images = torch.from_numpy(part.images[ix]).float() / 255
        estimated = locator(actor, images.split(64))
        dx = motion(ticks, x)
        de = motion(ticks, estimated)
        x_error.extend(np.abs(estimated - x))
        dx_error.extend(np.abs(de - dx))
        expert_native.append((x, dx))
        expert_camera.append((estimated, de))
        runs = dwell(part.replay_words[first:first + RELATIVE_TICKS])
        expert_dwell.extend(runs)
        per_expert.append(dict(source_id=part.source_id, author=part.author, native_dwell=describe_dwell(runs),
                               native_player_x=describe_lateral([(x, dx)])))
    for r in src["policy_rows"]:
        first = r["original_letty_name_entry"]
        if first is None:
            continue
        case = credits / f"{r['seed']}-parent"
        trace = case / "policy-trace.npz"
        require(sha(trace) == r["trace_sha256"], "Original camera changed")
        _, native = slot_words(case, table(case / "native-input.csv"), "game_start")
        span = r["counts"][f"name_entry_first_{RELATIVE_TICKS}_ticks"]["native_words"]
        words = np.asarray([native[1][tick] for tick in range(first + 1, first + span + 1)])
        runs = dwell(words)
        policy_dwell.extend(runs)
        with np.load(trace, allow_pickle=False) as recorded:
            ticks = recorded["native_tick"]
            j = np.flatnonzero((ticks >= first) & (ticks <= first + RELATIVE_TICKS))
            frames = recorded["frames"]
            estimated = locator(actor, frame_pairs(frames[j], frames[j-1]).split(64))
            de = motion(ticks[j], estimated)
        policy_camera.append((estimated, de))
        per_policy.append(dict(seed=r["seed"], native_dwell=describe_dwell(runs),
                               camera_estimated_player_x=describe_lateral([(estimated, de)])))
    data = dict(role="train", signed_action_audit_sha256=sha(audit_path), frozen_camera_actor_sha256=PARENT,
                horizon_original_ticks=RELATIVE_TICKS, authors=len(per_expert), parent_originals=len(per_policy),
                human_native_dwell=describe_dwell(expert_dwell), parent_native_dwell=describe_dwell(policy_dwell),
                human_native_player_x=describe_lateral(expert_native),
                human_camera_estimated_player_x=describe_lateral(expert_camera),
                parent_camera_estimated_player_x=describe_lateral(policy_camera),
                native_human_calibration_absolute_x_error_px_q50_q90=np.quantile(x_error, [.5, .9]).tolist(),
                native_human_calibration_absolute_four_tick_dx_error_px_q50_q90=np.quantile(dx_error, [.5, .9]).tolist(),
                per_expert=per_expert, per_policy=per_policy,
                scope=("Dwell is actual repeated direction from serialized native words. Runs at interval boundaries can be cut. "
                       "Player x is native ground truth only for human replay, with the identical frozen visual locator scored "
                       "on both cohorts. Neither archived source contains independently signed boss x, so this cannot measure aim relative to Letty."))
    write(output, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archives", "credits", "audit_path", "actor_path", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
