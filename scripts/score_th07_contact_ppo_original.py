"""Independently verify the protected-PPO original Normal Game Start pilot."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.score_th07_stage1_movement_native import measurement, paired
from scripts.th07_retail_fragment_intake import require, sha, PARENT


ARMS = ("parent", "contact")
SEEDS = (21770811, 21770812, 21770813, 21770814)
CONFIRMATION_SEEDS = tuple(range(21770831, 21770839))
GENERATION_TWO_SEEDS = tuple(range(21770841, 21770845))
ROOT_EXPANDED_SEEDS = tuple(range(21770871, 21770875))
THREE_HOST_SEEDS = tuple(range(21770875, 21770879))
GENERATION_THREE_SEEDS = tuple(range(21770881, 21770885))
FOUR_HOST_ROOT_SEEDS = (21770891, 21770892)


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    data = json.dumps(value, indent=2, sort_keys=True) + "\n"
    temp = path.with_suffix(".pending")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def report(rows, seeds):
    known = [e for e in rows if e["physical_endpoint_verified"]]
    exact = [e for e in known if e["qualified"]]
    pure = [e for e in exact if not e["skipped_decisions"]
            and e["pure_complete_windows"] == e["full_four_tick_windows"]]
    metrics = {}
    for arm in ARMS:
        group = [r for r in known if r["arm"] == arm]
        group_exact = [r for r in exact if r["arm"] == arm]
        pure_count = sum(r["arm"] == arm for r in pure)
        letty = [dict(seed=r["seed"], tick=r["letty_name_witness"]["native_tick"],
                      spares=r["letty_name_witness"]["native_spares"], bombs=r["letty_name_witness"]["native_bombs"])
                 for r in group_exact if r.get("letty_name_witness")]
        metrics[arm] = dict(assigned=len(seeds), verified_original_endpoints=len(group), exact_controls=len(group_exact),
                            pure_four_tick_controls=pure_count,
                            stage2=sum(r["stage2_reached"] for r in group), endings=sum(r["ending"] for r in group),
                            letty_visible=len(letty), letty_visible_with_spare=sum(e["spares"] > 0 for e in letty),
                            letty_entry=letty,
                            stage1_ticks=sum(r["stage1_native_ticks"] for r in group_exact),
                            deaths=sum(r["actual_deaths"] for r in group_exact),
                            bombs_spent=sum(r["native_bomb_units_spent"] for r in group_exact),
                            terminal_stock_counts=dict(Counter(str(r["terminal_stock"]) for r in group)))
    evidence = {(row["seed"], row["arm"]): row for row in exact}
    joint = [[evidence[seed, arm] for arm in ARMS] for seed in seeds if all((seed, arm) in evidence for arm in ARMS)]
    rates = None
    if joint:
        exposure = np.asarray([[e["stage1_playable_native_ticks"] for e in row] for row in joint])
        events = np.asarray([[e["stage1_deaths"] for e in row] for row in joint])
        indices = np.random.default_rng(seeds[0]).integers(0, len(joint), size=(20000, len(joint)))
        observed = 1000 * events.sum(0) / exposure.sum(0)
        samples = events[indices].sum(1) / exposure[indices].sum(1)
        valid = samples[:, 0] > 0
        rates = dict(pairs=len(joint), deaths_per_1000_native_ticks=dict(zip(ARMS, observed.tolist(), strict=True)),
                     candidate_to_parent=observed[1] / observed[0] if observed[0] > 0 else None,
                     ratio_bootstrap_95=np.quantile(samples[valid, 1] / samples[valid, 0], [.025, .975]).tolist() if valid.any() else None)
    return dict(arms=metrics, physical_pairs=paired(known, arms=ARMS, seeds=seeds), exact_pairs=paired(exact, arms=ARMS, seeds=seeds),
                pure_four_tick_pairs=paired(pure, arms=ARMS, seeds=seeds),
                paired_stage1_death_rate=rates,
                control_note="The original qualified threshold permits up to 0.5% imperfect control windows. "
                             "The separate four-tick sensitivity requires zero such windows and zero skipped decisions.")


def run(study, calibration, parent, contact, registration):
    torch.set_num_threads(1)
    planpath = study / "protocol.json"
    require(sha(planpath) == registration, "Original registration changed")
    plan = load(planpath)
    paths = dict(parent=parent, contact=contact)
    next_generation = plan.get("generation", 1) >= 2
    require(plan["role"] == "held" and (sha(parent) != PARENT if next_generation else sha(parent) == PARENT)
            and {k: sha(p) for k, p in paths.items()} == plan["models"],
            "Original held actor hashes differ")
    lanes = plan["lanes"]
    comparisons = {"expanded-root": ROOT_EXPANDED_SEEDS, "larger-gen2": THREE_HOST_SEEDS,
                   "third-generation": GENERATION_THREE_SEEDS, "four-host-root-primary": FOUR_HOST_ROOT_SEEDS}
    default = GENERATION_TWO_SEEDS if next_generation else CONFIRMATION_SEEDS if plan.get("independent_confirmation") else SEEDS
    seeds = comparisons.get(plan.get("comparison"), default)
    require(len(lanes) == 2 * len(seeds) and {(r["seed"], r["arm"]) for r in lanes} == {(s, a) for s in seeds for a in ARMS}
            and all(r["role"] == "held" and r["sha256"] == plan["models"][r["arm"]] for r in lanes),
            "Original held roster differs")
    template = calibration / "original-letty-camera-template.npz"
    require(sha(template) == load(calibration / "camera-template-calibration.json")["template_sha256"],
            "Frozen original Letty glyph differs")
    with np.load(template, allow_pickle=False) as archive:
        glyphs = archive["name"], archive["tail"]
    actors = {k: torch.jit.load(str(p), map_location="cpu").eval() for k, p in paths.items()}
    receipts = study / "independent-intake"
    receipts.mkdir(exist_ok=True)
    started = time.monotonic()
    while time.monotonic() - started < 60 * 60:
        seen = []
        for row in lanes:
            case = f"{row['seed']}-{row['arm']}"
            raw = study / "raw" / case
            transfer = raw / "source-transfer.json"
            path = receipts / f"{case}.json"
            if transfer.is_file() and not path.is_file():
                result = measurement(raw, row, actors[row["arm"]], glyphs, protocol_sha256=registration)
                save(path, result)
                print(case, result.get("outcome"), result.get("stage1_native_ticks"), result["qualified"], flush=True)
            if path.is_file():
                result = load(path)
                require(result["protocol_sha256"] == registration and result["source_transfer_sha256"] == sha(transfer),
                        "Original raw evidence changed after receipt")
                seen.append((result, path))
        if len(seen) == len(lanes):
            result = report([r for r, _ in seen], seeds)
            result.update(role="held", protocol_sha256=registration, cases={p.name: sha(p) for _, p in seen})
            save(study / "independent-results.json", result)
            print(json.dumps(result["arms"]), flush=True)
            return
        time.sleep(5)
    raise TimeoutError("At least one enrolled original disposition remains open")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "calibration", "parent", "contact"):
        parser.add_argument(name, type=Path)
    parser.add_argument("registration")
    run(**vars(parser.parse_args()))
