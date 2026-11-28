"""Score independent original TH07 approach pairs after the HUD reward pilot."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import torch

from scripts.admit_th07_route_train import find_target
from scripts.audit_th07_normal_letty_reach import load
from scripts.score_th07_held_practice import event_rows
from scripts.th07_retail_fragment_intake import (
    DATA, GAME, OBSERVER, camera_rows, game_over_boundary, native_controls, require, sha, slot_words, table,
)
from scripts.th08_camera_history import reconstruct
from scripts.train_full_resolution_camera_ppo import chosen


def observe(folder, registered, registration_sha, model, glyphs):
    endpoint = load(folder / "finished-game.json")
    reset = load(folder / "qualification.json")
    require(all(endpoint[key] == registered[key] for key in (
        "seed", "role", "arm", "scenario", "initial_spares", "initial_bombs", "decision_cap"))
        and endpoint["role"] == "held" and endpoint["registration_sha256"] == registration_sha
        and endpoint["policy_sha256"] == registered["policy_sha256"]
        and endpoint["policy_observation"] == "playfield-rgb-stock-hud" and reset["game_sha256"] == GAME
        and reset["data_sha256"] == DATA and reset["warp"] == "Stage Portion"
        and reset["native_observed"] == [registered["initial_spares"], registered["initial_bombs"]]
        and min(reset["stage_menu_glyph_iou"][key] for key in ("stage_portion", "second_half_1")) >= .84,
        "Review the original route roster, HUD mode and original difficulty/section")
    archive = run_path(str(OBSERVER / "record_proof.py"))["verify_archive"](folder)
    native, control, applied, phase, points = (table(folder / name) for name in (
        "native-input.csv", "controls.csv", "applied.csv", "spell-phase.csv", "point-observer.csv"))
    require(reset["source_sha256"]["native-input.csv"] == sha(folder / "native-input.csv")
            and np.all(native["rank"] == 1) and np.all(native["shot"] == 0) and not np.any(native["continues"]),
            "The original native action and resource record changed")
    origin = points[points["replay_tick"] == 1]
    require(len(origin) and np.all(origin["timeline0"] == 3108) and np.all(origin["timeline1"] == 3108),
            "Original timeline does not confirm the post-Cirno warp")
    trace = folder / "policy-trace.npz"
    require(sha(trace) == endpoint["policy_trace_sha256"], "The paired RGB original trace changed")
    with np.load(trace, allow_pickle=False) as src:
        data = {key: src[key] for key in ("frames", "hud_rgb", "action", "logp", "value", "native_tick", "camera_ns")}
    camera = camera_rows(native, control, applied, data)
    live, slots = slot_words(folder, native, "practice")
    target = find_target(data["native_tick"], data["frames"], phase, points, slots[1], glyphs)
    witness = None
    if target is not None:
        n, witness = target
        end = camera[n]
        outcome = "letty_handoff"
    elif endpoint["outcome"] in ("game-over", "game_over") and not np.any(phase["boss_present"]):
        n = len(camera)
        end = game_over_boundary(native, endpoint, int(camera[0]["tick"]), int(camera[0]["tick"]) + registered["decision_cap"] * 4)
        outcome = "game_over"
    else:
        return dict(registered, outcome="unclassified", original_endpoint_sha256=sha(folder / "finished-game.json"))
    states = live[(live["ns"] >= camera[0]["ns"]) & (live["ns"] <= end["ns"])]
    require(len(states) and n > 1 and states[-1]["tick"] == end["tick"], "Missing exact route exposure")
    following = np.r_[camera[1:n], [end]].astype(native.dtype)
    action = data["action"][:n].astype(np.int64)
    move, focus, shot, bomb = action.T
    wanted = np.array([16, 0, 32])[move // 3] | np.array([64, 0, 128])[move % 3] | 4 * focus | shot | 2 * bomb
    require(np.array_equal(wanted, control["requested"][:n]) and np.array_equal(wanted, applied["requested_word"][:n]),
            "Original learned sampled keys and applied command disagree")
    _, timing = native_controls(camera[:n], following, wanted, slots, following["lives"] < camera[:n]["lives"], outcome, int(end["tick"]))
    max_lp, max_v = 0., 0.
    with torch.inference_mode():
        for start in range(0, n, 64):
            stop = min(n, start + 64)
            field = torch.from_numpy(reconstruct(data["frames"], start, stop, 1)).float() / 255
            hud = torch.from_numpy(data["hud_rgb"][start:stop]).float() / 255
            *heads, value = model(field, hud)
            logp = chosen(heads, torch.from_numpy(action[start:stop])).numpy()
            max_lp = max(max_lp, float(np.max(np.abs(logp - data["logp"][start:stop]))))
            max_v = max(max_v, float(np.max(np.abs(value[:, 0].numpy() - data["value"][start:stop]))))
    require(max_lp < 8e-4 and max_v < 3e-4, "Original two-input actor behavior did not replay")
    deaths, spends = event_rows(states, "misses"), event_rows(states, "bombs_used")
    return dict(registered, outcome=outcome, original_exposure=int(end["tick"] - camera[0]["tick"]),
                witness=witness, deaths=deaths, bomb_spends=spends, timing=timing,
                actual_early_bombs=sum(r["amount"] for r in spends if r["tick"] < 60),
                final_stock=[int(end["lives"]), int(end["bombs"])], native_control_archive_sha256=archive["journal_sha256"],
                reforward_logp_error=max_lp, reforward_critic_error=max_v, trace_sha256=sha(trace))


def run(study, parent, candidate, template):
    torch.set_num_threads(2)
    reg = study / "registration.json"
    plan = load(reg)
    paths = {"parent": parent, "prewave-ppo": candidate}
    keys = {arm: sha(path) for arm, path in paths.items()}
    require(keys == plan["policy_sha256"] and keys["parent"] != keys["prewave-ppo"], "Paired actor weights changed")
    models = {arm: torch.jit.load(str(path), map_location="cpu").eval() for arm, path in paths.items()}
    with np.load(template, allow_pickle=False) as bank:
        glyphs = [bank["name"], bank["tail"]]
    evidence = study / "evidence"
    evidence.mkdir(exist_ok=True)
    for row in plan["rows"]:
        arm, seed = row["arm"], row["seed"]
        case = study / "raw" / f"{seed}-{arm}"
        destination = evidence / f"{seed}-{arm}.json"
        if destination.is_file() or not (case / "qualification.json").is_file():
            continue
        try:
            result = observe(case, row, sha(reg), models[arm], glyphs)
        except (KeyError, OSError, ValueError, AssertionError) as exc:
            result = dict(row, outcome="unclassified", review_error=str(exc))
        with destination.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(result, file, sort_keys=True, indent=2)
            file.write("\n")
        print(json.dumps({key: result.get(key) for key in ("seed", "arm", "outcome", "actual_early_bombs", "final_stock")}))
    evaluate_pairs(plan, sha(reg), evidence, study / "paired-results.json")


def evaluate_pairs(plan, registration_sha, evidence, destination):
    arms = ("parent", "prewave-ppo")
    roster = sorted({row["seed"] for row in plan["rows"]})
    metrics = {}
    for arm in arms:
        results = []
        for seed in roster:
            path = evidence / f"{seed}-{arm}.json"
            if path.is_file():
                results.append(load(path))
        physical = [row for row in results if row["outcome"] in ("letty_handoff", "game_over")]
        metrics[arm] = dict(reports=len(results), known_outcomes=len(physical), assigned=len(roster),
                            first_wave_early_bombs=sum(row["actual_early_bombs"] for row in physical),
                            first_wave_early_bomb_credits=sum(row["actual_early_bombs"] > 0 for row in physical),
                            actual_pre_handoff_deaths=sum(event["amount"] for row in physical for event in row["deaths"]),
                            observed_handoffs=sum(row["outcome"] == "letty_handoff" for row in physical),
                            conditional_arrival_stock=[row["final_stock"] for row in physical if row["outcome"] == "letty_handoff"],
                            strict_timing=sum(row["timing"]["qualified"] for row in physical))
    seed_deltas = []
    for seed in roster:
        paths = [evidence / f"{seed}-{arm}.json" for arm in arms]
        if not all(path.is_file() for path in paths):
            continue
        parent, trial = map(load, paths)
        if parent["outcome"] == "unclassified" or trial["outcome"] == "unclassified":
            continue
        seed_deltas.append(dict(seed=seed, scenario=parent["scenario"],
                                early_bomb_count_delta=trial["actual_early_bombs"] - parent["actual_early_bombs"]))
    paired = None
    if seed_deltas:
        differences = np.asarray([row["early_bomb_count_delta"] for row in seed_deltas])
        samples = np.random.default_rng(21750400).choice(differences, (20000, len(differences)), replace=True)
        paired = dict(n=len(differences), candidate_minus_parent_mean=float(differences.mean()),
                      paired_bootstrap_95=np.quantile(samples.mean(1), [.025, .975]).tolist())
    result = dict(registration_sha256=registration_sha, assigned_pairs=len(roster), arms=metrics,
                  complete=all(stats["reports"] == stats["assigned"] for stats in metrics.values()),
                  exploratory_known_pairs=paired, per_pair=seed_deltas,
                  scope="Independent original practice starts. The interval describes confirmed physical pairs; ordinary Game Start was outside this study.")
    pending = destination.with_suffix(".pending")
    pending.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    pending.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "parent", "candidate", "template"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.study, args.parent, args.candidate, args.template)
