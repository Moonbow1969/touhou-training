"""Normalize the eight registered original Normal Lingering Cold TRAIN episodes."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from scripts.index_th07_smdp_windows import index_windows
from scripts.score_th07_held_practice import load, save
from scripts.score_th07_letty_full_horizon import LINGERING_COLD, REQUIRED, read_registration, verify
from scripts.th07_retail_fragment_intake import require, sha


SEEDS = tuple(range(21750301, 21750309))
RGB_SEEDS = tuple(range(21750321, 21750337))
SCENE = "letty_lingering_cold"
HORIZON = 12500
RGB_MODE = "capture-rgb-stock-hud"
HUD_SHAPE = (3, 16, 64)
RGB_ACTOR = "15ebd0f4f48998d4bebc2f3adf53fa12b667e5a8abce970edf22242791ef497f"
RGB_WORKER = "238889f597fbd616838a0c22b0a6c30bb840297dac2ca62ed0fa06cfa87176bb"


def menu_mask(path, box):
    x, y, w, h = box
    with Image.open(path) as image:
        raw = np.asarray(image.convert("RGB").crop((x, y, x + w, y + h)))
    return raw.min(axis=2) > 210


def frozen_menu(study, plan):
    root = study.parent / "th07-letty-lingering-cold-engineering"
    source = root / "raw" / str(plan["qualified_engineering_seed"])
    literal = source / "lingering-cold-original-menu.json"
    reference = source / "configured-practice.png"
    calibration = root / "accelerator-menu-review" / "menu-glyph-original-validation.json"
    fixed = plan["fixed_menu_match"]
    insist = plan["independent_engineering_sha256"]
    require(sha(literal) == plan["qualifying_literal_menu_sha256"] and sha(reference) == load(literal)["original_sha256"]
            and sha(calibration) == fixed["qualification_file_sha256"]
            and sha(root / f"independent-engineering-{plan['qualified_engineering_seed']}.json") == insist,
            "Registered original literal menu, fixed ROI or physical engineering anchor changed")
    return fixed, sha(reference), menu_mask(reference, fixed["box"])


def bind_rgb(folder, trace_path, normal, receipt):
    spec = load(folder / "finished-game.json")
    require(spec["policy_observation"] == RGB_MODE and spec["policy_trace_sha256"] == sha(trace_path)
            and spec["policy_trace_sha256"] == receipt["native_source_sha256"]["policy-trace.npz"],
            "Original RGB packet mode or signed camera archive changed")
    with np.load(trace_path, allow_pickle=False) as raw, np.load(normal, allow_pickle=False) as processed:
        rgb = raw["hud_rgb"]
        start = receipt["source_start_index"]
        end = start + receipt["decisions"]
        require(rgb.dtype == np.uint8 and rgb.shape == (len(raw["native_tick"]), *HUD_SHAPE)
                and len(rgb) == spec["actions"] and np.all(np.diff(raw["camera_ns"]) > 0)
                and np.array_equal(raw["frames"][start:end], processed["frames"])
                and np.array_equal(raw["native_tick"][start:end], processed["native_tick"])
                and np.array_equal(raw["action"][start:end], processed["action"]),
                "Original RGB sequence does not match the independently normalized native camera prefix")
    result = dict(raw_policy_observation=RGB_MODE, raw_policy_trace=trace_path.resolve().as_posix(),
                  raw_policy_trace_sha256=spec["policy_trace_sha256"], raw_hud_shape=list(rgb.shape),
                  raw_hud_dtype="uint8", raw_trace_normalized_slice=[start, end])
    if receipt["outcome"] == "native_tick_cutoff":
        boundary = folder / "boundary-hud-rgb.npy"
        exact = np.load(boundary, allow_pickle=False)
        require(exact.shape == HUD_SHAPE and exact.dtype == np.uint8
                and sha(boundary) == spec["boundary_hud_rgb_sha256"],
                "Exact original next RGB camera missing for live cutoff")
        result.update(boundary_hud_rgb=boundary.resolve().as_posix(), boundary_hud_rgb_sha256=sha(boundary))
    return result


def verify_literal(folder, planned, menu):
    fixed, reference_sha, reference = menu
    literal = load(folder / "lingering-cold-original-menu.json")
    actual = menu_mask(folder / "configured-practice.png", fixed["box"])
    overlap = float(np.count_nonzero(actual & reference) / max(1, np.count_nonzero(actual | reference)))
    require(literal["literal_roi"] == fixed["box"] and literal["source_reference_sha256"] == reference_sha
            and overlap >= fixed["minimum_iou"] and abs(overlap - literal["literal_iou"]) <= 1e-12
            and literal["difficulty"] == "Normal" and literal["stage"] == 1 and literal["power"] == 128
            and [literal["spares"], literal["bombs"]] == [planned["initial_spares"], planned["initial_bombs"]],
            "Current original menu does not reproduce the registered literal score or stock")
    return overlap


def normalize(folder, actor, planned, registration_hash, output, menu):
    overlap = verify_literal(folder, planned, menu)
    path = output / f"{planned['seed']}.npz"
    receipt_path = path.with_suffix(".json")
    if path.is_file() and receipt_path.is_file():
        verified = verify(folder, actor, planned, registration_hash)
        receipt = load(receipt_path)
        require(sha(path) == receipt["sha256"] and receipt["role"] == "train"
                and receipt["endpoint_sha256"] == verified["source_endpoint_sha256"]
                and receipt["registration_sha256"] == registration_hash
                and receipt["qualified"] == verified["qualified"],
                "Existing normalized original does not match its independent physical recheck")
    else:
        verified = verify(folder, actor, planned, registration_hash, path)
        receipt = verified.get("strict_source_receipt")
    row = dict(seed=planned["seed"], role="train", scene=SCENE, source_kind="practice", native_rank=1,
               qualified=verified["qualified"], outcome=verified["outcome"], native_ticks=verified["playable_native_ticks"],
               decisions=verified["sampled_actions"], verified_section_complete=verified["outcome"] == "practice_stage_clear",
               observed_original_spell_counts=verified["observed_original_spell_counts"],
               independently_confirmed_phase_prefix=verified["independently_confirmed_phase_prefix"],
               original_second_nonspell_stock=verified["verified_playable_phase_witnesses"].get("nonspell2_sub39", {}).get("first_stock"),
               original_final_spell_stock=verified["verified_playable_phase_witnesses"].get("normal_final_spell_id7", {}).get("first_stock"),
               original_second_nonspell_tick=verified["verified_playable_phase_witnesses"].get("nonspell2_sub39", {}).get("first_ordered_tick"),
               original_final_spell_tick=verified["verified_playable_phase_witnesses"].get("normal_final_spell_id7", {}).get("first_ordered_tick"),
               exact_original_menu_literal_iou=overlap,
               endpoint_sha256=verified["source_endpoint_sha256"], literal_original_menu_sha256=verified["original_lingering_cold_literal_sha256"])
    if receipt is not None:
        row.update(file=path.name, sha256=receipt["sha256"], receipt=receipt_path.name, receipt_sha256=sha(receipt_path))
    return row, verified


def watch(study, actor, output, registration, digest, rgb=False):
    plan = read_registration(study, registration, digest, actor)
    seeds = RGB_SEEDS if rgb else SEEDS
    require(plan["role"] == "train" and plan["cap_native_elapsed"] == HORIZON
            and set(row["seed"] for row in plan["rows"]) == set(seeds) and len(plan["rows"]) == len(seeds)
            and all(row["role"] == "train" and row["scenario"] == LINGERING_COLD for row in plan["rows"]),
            "Verifier requires the exact disjoint Lingering Cold TRAIN roster")
    if rgb:
        original_qualification = study.parent / "th07-rgb-hud-engineering" / "summary.json"
        require(plan["policy_observation"] == RGB_MODE and tuple(plan["rgb_shape"]) == HUD_SHAPE
                and plan["actor_sha256"] == RGB_ACTOR and plan["driver_sha256"]["learned-worker.py"] == RGB_WORKER
                and sha(original_qualification) == plan["original_rgb_qualification_sha256"],
                "The original signed RGB packet transport registration changed")
    enrollment = {row["seed"]: row for row in plan["rows"]}
    menu = frozen_menu(study, plan)
    output.mkdir(parents=True, exist_ok=True)
    completed = {}
    published = None
    start = time.monotonic()
    while time.monotonic() - start < 7200:
        for seed in seeds:
            if seed in completed:
                continue
            folder = study / "raw" / str(seed)
            target = output / f"{seed}-source.json"
            fault = folder / "attempt-failed.json"
            base = dict(seed=seed, role="train", scene=SCENE, source_kind="practice", native_rank=1,
                        registration_sha256=digest)
            if target.is_file():
                row = load(target)
            elif fault.is_file():
                status = load(fault)
                require(status["seed"] == seed and status["role"] == "train", "Wrong original TRAIN failure source")
                row = dict(base, qualified=False, original_failure_sha256=sha(fault), technical_failure=status)
                save(target, row)
            elif all((folder / name).is_file() for name in (*REQUIRED, "lingering-cold-original-menu.json")):
                original = load(folder / "finished-game.json")
                if original["outcome"] == "practice_stage_clear" and not (folder / "practice-result-visual.json").is_file():
                    continue
                try:
                    row, verified = normalize(folder, actor, enrollment[seed], digest, output, menu)
                    if rgb and "file" in row:
                        normal = output / row["file"]
                        receipt = output / row["receipt"]
                        row.update(bind_rgb(folder, folder / "policy-trace.npz", normal, load(receipt)))
                        duration = output / f"{seed}-duration.npz"
                        duration_receipt = duration.with_suffix(".json")
                        if not (duration.is_file() and duration_receipt.is_file()):
                            index_windows(folder, normal, receipt, duration)
                        packed = load(duration_receipt)
                        require(packed["compressed_index_sha256"] == sha(duration) and packed["trace_sha256"] == row["sha256"]
                                and packed["prior_receipt_sha256"] == row["receipt_sha256"],
                                "Original timing index was not generated from the authenticated original source")
                        row.update(duration_sidecar=duration.name, duration_sha256=sha(duration),
                                   duration_receipt=duration_receipt.name, duration_receipt_sha256=sha(duration_receipt),
                                   smdp_pure_actor_windows=packed["all_native_words_equal_requested"],
                                   smdp_missing_original_native_slots=packed["missing_native_word_slots"])
                    audit_path = output / f"{seed}-physical.json"
                    save(audit_path, verified)
                    row.update(registration_sha256=digest, physical_audit=audit_path.name, physical_audit_sha256=sha(audit_path))
                except (OSError, ValueError, KeyError, AssertionError) as exc:
                    row = dict(base, qualified=False, technical_failure=str(exc),
                               original_endpoint_sha256=sha(folder / "finished-game.json"))
                save(target, row)
            else:
                continue
            require(row["seed"] == seed and row["role"] == "train" and row["registration_sha256"] == digest,
                    "Existing Lingering Cold receipt changed declared provenance")
            completed[seed] = row
            print(json.dumps({k: row.get(k) for k in ("seed", "qualified", "outcome", "native_ticks")}), flush=True)
        if published != len(completed):
            missing = [seed for seed in seeds if seed not in completed]
            rows = [completed[seed] for seed in seeds if seed in completed]
            save(output / "intake-index.json", dict(registration_sha256=digest, role="train", complete=not missing,
                                                     original_capture_mode=RGB_MODE if rgb else "playfield",
                                                     missing=missing, rows=rows, qualified=sum(row["qualified"] for row in rows),
                                                     original_verified_section_completions=sum(row.get("verified_section_complete", False)
                                                                                               for row in rows)))
            if not missing:
                return
            published = len(completed)
        time.sleep(8)
    raise TimeoutError("A registered Lingering Cold TRAIN source remained unresolved after two hours")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("actor", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("registration_sha256")
    cli.add_argument("--registration", default="registration.json")
    cli.add_argument("--rgb", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    watch(args.study, args.actor, args.output, args.registration, args.registration_sha256, args.rgb)
