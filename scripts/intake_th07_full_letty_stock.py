"""Independently admit only registered full Letty stock-stratified original TRAIN credits."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch

from scripts.index_th07_smdp_windows import index_windows
from scripts.score_th07_held_practice import load, save
from scripts.score_th07_letty_full_horizon import REQUIRED, read_registration, verify
from scripts.th07_retail_fragment_intake import PARENT, require, sha


SEEDS = tuple(range(21752901, 21752909))
REGISTRATION_SHA256 = "7e9b2cd15742d4c29426e7553aad3cbd53a324423838df45ffc50b1566fcc59c"
COLLECTOR_SHA256 = "f457e0da52d5bc810eed729a8f447fe3dec6c6af481faa99f5591bb5cf1b1f34"
STOCK_SCENES = {"letty-0-0", "letty-0-1", "letty-0-2", "letty-2-3"}


def engineering_gate(study):
    root = study.parent / "th07-letty-phase-stock-engineering"
    marker = root / "engineering-pass.json"
    raw = root / "raw/21769529"
    proof = load(marker)
    require(proof["role"] == "engineering" and proof["approved"] is True and proof["physical_authored_input"] is False
            and proof["scenario"] == "letty-0-2" and proof["native_stock"] == [0, 2]
            and proof["source_sha256"] == sha(raw / "qualification.json")
            and proof["true_original_menu_image_sha256"] == sha(raw / "configured-practice.png")
            and proof["exact_four_tick_proof"] == sha(root / "native-engineering.json"),
            "Low-stock TRAIN rollout did not bind its excluded original engineering proof")
    if proof["physical_outcome"] == "native_tick_cutoff":
        require(proof["raw_boundary_sha256"] == sha(raw / "boundary-frame.npy"), "Low-stock engineering lost its actual playable cutoff frame")
    return sha(marker)


def power_witness(raw, row):
    path = raw / "practice-power-stock-proof.json"
    proof = load(path)
    require(proof["seed"] == row["seed"] and proof["role"] == "train"
            and proof["registration_sha256"] == REGISTRATION_SHA256
            and proof["policy_sha256"] == PARENT and proof["native_chapter"] == 1
            and proof["initial_stock"] == [row["initial_spares"], row["initial_bombs"]]
            and proof["menu_practice_power"] == 128 and proof["opening_HUD_MAX"] is True
            and proof["verified_Practice_Power_128"] is True
            and proof["menu_original"]["file_sha256"] == sha(raw / "configured-practice.png")
            and proof["opening_original"]["file_sha256"] == sha(raw / "full-opening.png"),
            "Original displayed Power 128 witness differs from attached TRAIN source")
    return sha(path)


def complete_stock_training(study, actor, output):
    plan = read_registration(study, "registration.json", REGISTRATION_SHA256, actor)
    rows = plan["rows"]
    require(plan["role"] == "train" and plan["source_kind"] == "practice" and plan["cap_native_elapsed"] == 15000
            and plan["actor_sha256"] == COLLECTOR_SHA256
            and tuple(sorted(r["seed"] for r in rows)) == SEEDS and all(r["role"] == "train" for r in rows)
            and Counter(r["scenario"] for r in rows) == {name: 2 for name in STOCK_SCENES}, "Full Letty TRAIN roster differs")
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    last_state = None
    start = time.monotonic()
    while time.monotonic() - start < 7200:
        for row in rows:
            seed = row["seed"]
            if seed in result:
                continue
            raw = study / "raw" / str(seed)
            audit_file = output / f"{seed}-source.json"
            failure = raw / "attempt-failed.json"
            base = dict(seed=seed, role="train", registration_sha256=REGISTRATION_SHA256,
                        scene="letty_full", source_kind="practice", scenario=row["scenario"], native_rank=1,
                        initial_spares=row["initial_spares"], initial_bombs=row["initial_bombs"])
            if audit_file.is_file():
                normalized_entry = load(audit_file)
                require(all(normalized_entry[key] == value for key, value in base.items()), "Scored case no longer binds TRAIN")
            elif failure.is_file():
                invalid = load(failure)
                require(invalid["seed"] == seed and invalid["role"] == "train", "Failed original was not enrolled in the TRAIN roster")
                normalized_entry = dict(base, qualified=False, physical_endpoint_verified=False,
                                        source_failure_sha256=sha(failure))
                save(audit_file, normalized_entry)
            elif all((raw / name).exists() for name in REQUIRED):
                if load(raw / "finished-game.json")["outcome"] == "practice_stage_clear" and not (raw / "practice-result-visual.json").is_file():
                    continue
                if row["scenario"] == "letty-0-2" and not (study.parent / "th07-letty-phase-stock-engineering/engineering-pass.json").is_file():
                    continue
                normalized_entry = dict(base)
                trace = output / f"{seed}.npz"
                receipt = trace.with_suffix(".json")
                try:
                    physical = verify(raw, actor, row, REGISTRATION_SHA256, trace, full_letty_train=True)
                    detail = output / f"{seed}-physical.json"
                    save(detail, physical)
                    normalized_entry.update(qualified=physical["qualified"], physical_endpoint_verified=True,
                        outcome=physical["outcome"], verify_sha256=sha(detail), physical_audit=detail.name,
                        independently_confirmed_phase_prefix=physical["independently_confirmed_phase_prefix"],
                        original_phase_witnesses=physical["verified_playable_phase_witnesses"],
                        original_spell_capture_counts=physical["observed_original_spell_counts"],
                        native_ticks=physical["playable_native_ticks"], stock_final=physical["end_stock"],
                        native_bombs_used=physical["native_bomb_units_spent"], native_deaths=physical["actual_deaths"],
                        original_endpoint_sha256=physical["source_endpoint_sha256"])
                    if physical.get("strict_source_receipt") and trace.is_file() and receipt.is_file():
                        duration = output / f"{seed}-duration.npz"
                        if duration.is_file() and duration.with_suffix(".json").is_file():
                            timing = load(duration.with_suffix(".json"))
                        else:
                            timing = index_windows(raw, trace, receipt, duration)
                        require(timing["compressed_index_sha256"] == sha(duration)
                                and timing["trace_sha256"] == sha(trace) and timing["prior_receipt_sha256"] == sha(receipt)
                                and timing["qualifies_for_original_fitter"] == physical["qualified"],
                                "Native duration did not independently bind the original TRAIN sequence")
                        require(not physical["qualified"] or timing["missing_native_word_slots"] == 0,
                                "The strict TRAIN original lacks native slot evidence")
                        normalized_entry.update(file=trace.name, sha256=sha(trace), receipt=receipt.name,
                            receipt_sha256=sha(receipt), duration_sidecar=duration.name, duration_sha256=sha(duration),
                            duration_receipt=duration.with_suffix(".json").name, duration_receipt_sha256=sha(duration.with_suffix(".json")),
                            decisions=timing["decision_windows"], native_word_slots=timing["native_word_slots"],
                            smdp_pure_actor_windows=timing["all_native_words_equal_requested"])
                except (OSError, ValueError, KeyError, AssertionError) as error:
                    normalized_entry.update(qualified=False, technical_failure_kind=type(error).__name__,
                                            physical_endpoint_verified=normalized_entry.get("physical_endpoint_verified", False),
                                            original_endpoint_sha256=sha(raw / "finished-game.json"))
                    print(seed, type(error).__name__, str(error), flush=True)
                save(audit_file, normalized_entry)
            else:
                continue
            result[seed] = normalized_entry
            print(json.dumps({key: normalized_entry.get(key) for key in ("seed", "qualified", "scenario", "outcome", "native_ticks")}), flush=True)
        pending_power = [seed for seed, r in result.items() if r["qualified"]
                         and not (study / "raw" / str(seed) / "practice-power-stock-proof.json").is_file()]
        state = len(result), tuple(sorted(pending_power))
        if last_state != state:
            remaining = sorted((set(SEEDS) - set(result)) | set(pending_power))
            all_attempted = [result[seed] for seed in SEEDS if seed in result]
            admitted = []
            for entry in all_attempted:
                seed = entry["seed"]
                if entry["qualified"] and seed not in pending_power:
                    enriched = dict(entry, power_128_source_sha256=power_witness(study / "raw" / str(seed), entry))
                    if entry["scenario"] == "letty-0-2":
                        enriched["excluded_engineering_0_2_gate_sha256"] = engineering_gate(study)
                    admitted.append(enriched)
            index = output / "intake-index.json"
            save(index, dict(role="train", complete=not remaining, missing=remaining,
                             registration_sha256=REGISTRATION_SHA256, rows=all_attempted, qualified=len(admitted),
                             awaiting_power_witnesses=sorted(pending_power)))
            if not remaining:
                save(output / "optimizer-manifest.json", dict(role="train", mode="full-letty-stock", duration_model="native-smdp",
                    policy_sha256=PARENT, registration_sha256=REGISTRATION_SHA256, intake_index_sha256=sha(index),
                    registered_seeds=list(SEEDS), rows=admitted, excluded_seeds=[r["seed"] for r in all_attempted if not r["qualified"]],
                    allocated_stock=Counter(r["scenario"] for r in all_attempted), admitted_stock=Counter(r["scenario"] for r in admitted)))
                return
            last_state = state
        time.sleep(8)
    raise TimeoutError("An assigned full-Letty TRAIN credit has not yet sealed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "actor", "output"):
        parser.add_argument(name, type=Path)
    complete_stock_training(**vars(parser.parse_args()))
