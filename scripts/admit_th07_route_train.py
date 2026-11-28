"""Seal true Letty handoffs and ordinary pre-handoff losses for a route update."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_th07_normal_letty_reach import features, load, match, related
from scripts.score_th07_held_practice import event_rows
from scripts.score_th07_letty_full_horizon import phase_signatures
from scripts.th07_native_duration import actor_eligible
from scripts.th07_retail_fragment_intake import (
    PARENT, camera_rows, game_over_boundary, intake_fragment, require, sha, slot_words, table,
)


PURPOSE = "TH07 original Normal post-Cirno RGB parent training pilot"
SEED_RANGES = (set(range(21750201, 21750209)), set(range(21750211, 21750219)))


def find_target(ticks, frames, phase, points, key_slots, glyphs):
    labels = phase_signatures(phase)[0] & (phase["stage_tick"] > 0) & (phase["supervisor"] == 2)
    boss = {int(row["stage_tick"]) for row in phase[labels]
            if key_slots.get(int(row["stage_tick"])) == (int(row["native_keys"]) & 247)}
    if len(boss) < 2:
        return None
    scores = match(features(frames), glyphs)
    for index in related(scores, ticks):
        triplet = ticks[index:index + 3]
        if not all(int(t) in boss for t in triplet):
            continue
        native = points[(points["replay_tick"] == ticks[index]) & (points["timeline1"] >= 5043)]
        if len(native):
            return int(index), dict(name_ticks=triplet.tolist(), name_scores=scores[index:index + 3].tolist(),
                                    timeline_at_witness=int(native[0]["timeline1"]), points_at_witness=int(native[0]["point_total"]))
    return None


def seal(folder, row, original_registration_sha, actor, glyphs, output):
    ref = folder / "finished-game.json"
    endpoint = load(ref)
    reset = load(folder / "qualification.json")
    names = ("role", "seed", "scenario", "host", "initial_spares", "initial_bombs", "decision_cap")
    require(all(row[key] == endpoint[key] for key in names) and endpoint["role"] == "train"
            and endpoint["registration_sha256"] == original_registration_sha and endpoint["source_kind"] == "practice"
            and endpoint["policy_observation"] == "capture-rgb-stock-hud" and endpoint["policy_sha256"] == PARENT
            and reset["warp"] == "Stage Portion" and reset["scenario"] == row["scenario"]
            and reset["native_observed"] == [row["initial_spares"], row["initial_bombs"]]
            and min(reset["stage_menu_glyph_iou"][g] for g in ("stage_portion", "second_half_1", "starting_spares", "starting_bombs")) >= .84,
            "The original credit does not match its signed post-Cirno reset")
    native, controls, applied, phase, points = (table(folder / f) for f in (
        "native-input.csv", "controls.csv", "applied.csv", "spell-phase.csv", "point-observer.csv"))
    closure = table(folder / "spell-monitor-closure.csv")
    start_clock = points[points["replay_tick"] == 1]
    require(len(start_clock) and np.all(start_clock["timeline0"] == 3108) and np.all(start_clock["timeline1"] == 3108)
            and np.all(start_clock["point_total"] == 0) and np.all(start_clock["point_extends"] == 0)
            and np.all(start_clock["spares"] == row["initial_spares"]) and np.all(start_clock["bombs"] == row["initial_bombs"])
            and len(closure) == 1 and closure["reason"][0] == "worker_finished"
            and int(closure["monotonic_ns"][0]) >= int(phase["ns"][-1])
            and int(phase["stage_tick"][phase["supervisor"] == 2].max(initial=0)) >= endpoint["last_tick"],
            "The route starts or closes at an unverified original clock")
    path = folder / "policy-trace.npz"
    require(sha(path) == endpoint["policy_trace_sha256"], "The original HUD trace changed")
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in ("native_tick", "camera_ns", "frames", "hud_rgb", "action", "logp", "value")}
    camera = camera_rows(native, controls, applied, arrays)
    live, slots = slot_words(folder, native, "practice")
    ticks = arrays["native_tick"]
    require(len(camera) == len(ticks) and arrays["hud_rgb"].shape == (len(ticks), 3, 16, 64)
            and arrays["frames"].dtype == arrays["hud_rgb"].dtype == np.uint8, "Incomplete same-clock original HUD")
    found = find_target(ticks, arrays["frames"], phase, points, slots[1], glyphs)
    handoff = None
    if found:
        n, handoff = found
        end = camera[n]
        horizon = int(end["tick"] - ticks[0])
        target = "letty_handoff"
    elif endpoint["outcome"] in ("game-over", "game_over"):
        n = len(ticks)
        horizon = 4 * row["decision_cap"]
        end = game_over_boundary(native, endpoint, int(ticks[0]), int(ticks[0]) + horizon)
        target = "game_over_before_handoff"
        # A witnessed original boss phase with a missing/late glyph is ambiguous.
        if np.any(phase_signatures(phase)[0] & (phase["stage_tick"] <= end["tick"])):
            return dict(row, target="ambiguous_boss_visual", original_endpoint_sha256=sha(ref), admitted=False)
    else:
        return dict(row, target="missing_uncensored_handoff", original_endpoint_sha256=sha(ref), admitted=False)
    physical = intake_fragment(folder, actor, None, horizon=horizon)
    require(physical["decisions"] == n and physical["native_elapsed_ticks"] == end["tick"] - ticks[0]
            and int(ticks[0]) < int(end["tick"]), "Frozen original source failed route boundary replay")
    exposure = np.arange(ticks[0] + 1, end["tick"] + 1)
    missing = [int(t) for t in exposure if int(t) not in slots[1]]
    if missing:
        return dict(row, target=target, native_readback_gaps=missing, original_endpoint_sha256=sha(ref), admitted=False)
    duration = np.diff(np.r_[ticks[:n], end["tick"]])
    requested = controls["requested"][:n]
    actual = np.asarray([slots[1][int(t)] for t in exposure])
    actor_mask = actor_eligible(requested, actual, duration)
    boundary_index = n if handoff else n - 1
    out = output / f"{row['seed']}.npz"
    np.savez_compressed(out, **{key: arrays[key][:n] for key in ("frames", "hud_rgb", "action", "logp", "value")},
                        state_spares=np.r_[camera["lives"][:n], end["lives"]], state_bombs=np.r_[camera["bombs"][:n], end["bombs"]],
                        native_tick=np.r_[ticks[:n], end["tick"]], actor_mask=actor_mask,
                        boundary_frame=arrays["frames"][boundary_index], boundary_hud=arrays["hud_rgb"][boundary_index])
    stock = (int(end["lives"]), int(end["bombs"]))
    physical_states = live[(live["ns"] >= camera[0]["ns"]) & (live["ns"] <= end["ns"])]
    return dict(row, target=target, handoff=handoff, admitted=True, original_endpoint_sha256=sha(ref),
                decisions=n, actual_key_matched_decisions=int(actor_mask.sum()), observed_elapsed=int(duration.sum()),
                original_initial_stock=list(reset["native_observed"]), remaining_stock=list(stock),
                native_spends=event_rows(physical_states, "bombs_used"), native_misses=event_rows(physical_states, "misses"),
                healthy_arrival=bool(handoff and any(stock)), proof=physical,
                path=out.name, sha256=sha(out), original_registration_sha256=original_registration_sha)


def admit(studies, actor, glyph_bank, output):
    require(sha(actor) == PARENT, "Expected the original route behavior policy")
    with np.load(glyph_bank, allow_pickle=False) as glyph:
        glyphs = [glyph["name"], glyph["tail"]]
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for study in studies:
        path = study / "registration.json"
        plan = load(path)
        registered = plan["rows"]
        require({row["seed"] for row in registered} in SEED_RANGES and len(registered) == 8
                and all(row["role"] == "train" and row["arm"] == "parent" for row in registered),
                "Expected one immutable eight-credit route TRAIN stratum")
        for row in registered:
            folder = study / "raw" / str(row["seed"])
            if not (folder / "qualification.json").is_file():
                rows.append(dict(row, target="awaiting_source_or_unqualified_original", admitted=False))
                continue
            try:
                rows.append(seal(folder, row, sha(path), actor, glyphs, output))
            except (KeyError, RuntimeError, ValueError, OSError, AssertionError) as exc:
                rows.append(dict(row, target="could_not_verify", admitted=False, source_disposition=str(exc)))
    destination = output / "manifest.json"
    pending = destination.with_suffix(".pending")
    pending.write_text(json.dumps(dict(role="train", purpose=PURPOSE, source_glyph_bank_sha256=sha(glyph_bank),
                                       behavior_sha256=PARENT, rows=rows), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(destination)
    print(json.dumps([(r["seed"], r["target"], r.get("remaining_stock"), r.get("source_disposition")) for r in rows]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("actor", "glyph_bank", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("studies", nargs="+", type=Path)
    args = parser.parse_args()
    admit(args.studies, args.actor, args.glyph_bank, args.output)
