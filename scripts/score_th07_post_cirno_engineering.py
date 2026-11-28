"""Validate the original TH07 practice warp, point events and Letty handoff."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_th07_normal_letty_reach import features, load, match, related
from scripts.th07_retail_fragment_intake import PARENT, intake_fragment, require, sha, table


def stage_row(points, tick):
    at = points[points["replay_tick"] == tick]
    require(len(at) > 0, f"Missing original point and stock readings at tick {tick}")
    stable = tuple(int(at[field][0]) for field in ("timeline0", "timeline1", "point_total", "point_extends", "spares", "bombs"))
    require(all(tuple(int(row[field]) for field in ("timeline0", "timeline1", "point_total", "point_extends", "spares", "bombs")) == stable
                for row in at), f"Conflicting original point reads at tick {tick}")
    t0, t1, collected, extends, spares, bombs = stable
    return dict(native_tick=tick, timeline0=t0, timeline1=t1, point_items=collected, point_extends=extends, spares=spares, bombs=bombs)


def score(folder, registration, template, checkpoint, destination):
    registered = load(registration)
    endpoint = load(folder / "finished-game.json")
    reset = load(folder / "qualification.json")
    require(endpoint["registration_sha256"] == sha(registration) and any(row["seed"] == endpoint["seed"] for row in registered["rows"])
            and endpoint["role"] == "engineering" and endpoint["source_kind"] == "practice"
            and reset["warp"] == "Stage Portion" and endpoint["scenario"] == "post-cirno-2-3"
            and reset["native_observed"] == [2, 3] and reset["rank"] == "Normal" and reset["source_save_present"] is False,
            "Invalid registered original Stage Portion calibration")
    require(reset["source_sha256"]["configured-practice.png"] == sha(folder / "configured-practice.png"),
            "The original Stage Portion menu changed")
    proof = intake_fragment(folder, checkpoint, None, horizon=registered["cap_native_elapsed"], expected_policy_sha=PARENT)
    points = table(folder / "point-observer.csv")
    phase = table(folder / "spell-phase.csv")
    closure = table(folder / "spell-monitor-closure.csv")
    require(closure["reason"][0] == "worker_finished" and closure["last_stage_tick"][0] >= endpoint["last_tick"],
            "Boss phase observer cut off before the original worker")
    require(points["replay_tick"].max() >= endpoint["last_tick"]
            and (folder / "point-observer.log").read_text().startswith("close=owner_finished "),
            "Point observer did not reach the final same-credit camera")
    first = stage_row(points, 1)
    require((first["timeline0"], first["timeline1"], first["spares"], first["bombs"], first["point_items"]) == (3108, 3108, 2, 3, 0),
            "The first stable playable original row does not identify the signed warp and stock")
    wave = stage_row(points, 60)
    require(wave["timeline0"] == 3167, "The first ordinary wave is misaligned after the original warp")
    spawn = phase[(phase["boss_present"] == 1) & (phase["boss_sub"] == 31)]
    engagement = phase[(phase["boss_present"] == 1) & (phase["boss_sub"] == 38) & (phase["active"] == 0)
                       & (phase["timer_callback_tick"] == 2400) & (phase["timer_callback_sub"] == 42)]
    require(len(spawn) > 1 and len(engagement) > 1 and spawn["stage_tick"][0] < engagement["stage_tick"][0],
            "The signed physical route did not witness the original boss spawn and first nonspell in order")
    spawn_tick = int(spawn["stage_tick"][0])
    engagement_tick = int(engagement["stage_tick"][0])
    main = stage_row(points, engagement_tick)
    require(main["timeline1"] >= 5043, "The original board has not executed the TH07 Letty spawn trigger")
    with np.load(template, allow_pickle=False) as glyphs, np.load(folder / "policy-trace.npz", allow_pickle=False) as trace:
        ticks = trace["native_tick"]
        name = match(features(trace["frames"]), [glyphs["name"], glyphs["tail"]])
        adjacent = related(name, ticks)
        native_fight = set(engagement["stage_tick"])
        during_boss = [i for i in adjacent if all(tick in native_fight for tick in ticks[i:i + 3])]
        require(len(during_boss) > 0, "The native boss first-nonspell phase lacks the game camera Letty witness")
        i = int(during_boss[0])
        main.update(detected_name_ticks=ticks[i:i + 3].tolist(), name_scores=[float(v) for v in name[i:i + 3]],
                    name_display_delay_ticks=int(ticks[i])-engagement_tick,
                    at_first_confirmed_name=stage_row(points, int(ticks[i])))
    collected = points[(points["replay_tick"] > 0) & (points["replay_tick"] <= engagement_tick)
                       & (points["interval"] == "point_items_collected")]
    thresholds = points[(points["replay_tick"] > 0) & (points["replay_tick"] <= engagement_tick)
                        & (points["interval"] == "point_threshold_crossed")]
    report = dict(
        registered_sha256=sha(registration), scope="Momentum original Normal engineering, excluded from all optimizer and held samples",
        selected_warp="Stage 1, Stage Portion, Second Half #1", earliest_stable_native=first,
        first_ordinary_wave_clock=wave, original_letty_present_at=stage_row(points, spawn_tick), original_letty_handoff=main,
        individually_witnessed_point_increments=len(collected), witnessed_thresholds=len(thresholds), endpoint=proof,
        artefact_sha256={name: sha(folder / name) for name in (
            "configured-practice.png", "original-spell-0540.png", "point-observer.csv", "spell-phase.csv",
            "spell-monitor-closure.csv", "finished-game.json", "events.bin", "policy-trace.npz")},
        limits="No action depended on inventory, memory or a rule. This is one populated route start. The cap is a real subsequent camera with a native playable boundary."
    )
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(dict(first=first, main=main, collected=len(collected), thresholds=len(thresholds))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "registration", "template", "checkpoint", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.folder, args.registration, args.template, args.checkpoint, args.destination)
