"""Combine the fresh Movement-only full-credit comparison across isolated hosts."""

import argparse
import json
from pathlib import Path

import numpy as np

from native_mechanism import load_case
from score_history import read, score, sha


def scan(studies, actors, original, template, repo):
    results, enrollments = {}, []
    for study in studies:
        registry = study / "protocol.json"
        plan = read(registry)
        for row in plan["lanes"]:
            key = (row["seed"], row["arm"])
            assert key not in results and row["sha256"] == sha(actors[key[1]])
            case = study / "raw" / f"{key[0]}-{key[1]}"
            if not (case / "source-transfer.json").is_file():
                results[key] = dict(row, transfer_pending=True, known_endpoint=False)
                continue
            result = score(case, registry, actors[key[1]], original)
            if result["known_endpoint"]:
                result["verified_letty_nameplate"] = load_case(case, template, repo)["glyph"]
            results[key] = result
        enrollments.append({"name": study.name, "protocol_sha256": sha(registry)})
    pairs = []
    for seed in sorted({seed for seed, arm in results}):
        reference, candidate = (results[(seed, arm)] for arm in ("reference", "movement"))
        is_valid = all(row.get("original_strict", False) and row["known_endpoint"] for row in (reference, candidate))
        pairs.append(dict(seed=seed, host=reference["host"], physically_qualified_pair=is_valid,
                          stage1_tick_delta=candidate["stage1_native_ticks"] - reference["stage1_native_ticks"] if is_valid else None,
                          reference=reference, movement=candidate))
    return enrollments, pairs


def summarize_endpoints(pairs):
    endpoints = {}
    for arm in ("reference", "movement"):
        src = [row[arm] for row in pairs]
        counts = dict(stage2=sum(r["stage2"] for r in src), endings=sum(r["outcome"] == "ending" for r in src),
                      actual_bombs=sum(r["actual_bombs"] for r in src), stage1_deaths=sum(r["stage1_deaths"] for r in src),
                      stage1_native_ticks=sum(r["stage1_native_ticks"] for r in src),
                      visible_letty=sum(bool(r["verified_letty_nameplate"]) for r in src))
        counts["stage1_deaths_per_1000_ticks"] = 1000 * counts["stage1_deaths"] / counts["stage1_native_ticks"]
        endpoints[arm] = counts
    return endpoints


def summarize(registries, pairs):
    qualified = [pair for pair in pairs if pair["physically_qualified_pair"]]
    known = [pair for pair in pairs if all(pair[arm]["known_endpoint"] for arm in ("reference", "movement"))]
    study = dict(registries=registries, prospectively_registered_pairs=len(pairs), physically_qualified_pairs=len(qualified),
                 known_physical_endpoints=sum(row[arm]["known_endpoint"] for row in pairs for arm in ("reference", "movement")),
                 individual_pairs=pairs)
    if known:
        study["all_known_outcomes_sensitivity"] = summarize_endpoints(known)
    if not qualified:
        return study
    endpoints = summarize_endpoints(qualified)
    ref, move = endpoints["reference"], endpoints["movement"]
    ratio = (move["stage1_deaths_per_1000_ticks"] / ref["stage1_deaths_per_1000_ticks"]
             if ref["stage1_deaths"] else None)
    paired_delta = np.array([r["stage1_tick_delta"] for r in qualified])
    average = float(paired_delta.mean())
    study.update(endpoints=endpoints, candidate_minus_reference_mean_stage1_ticks=average,
                 stage1_deaths_per_tick_ratio=ratio,
                 first_screen=dict(minimum_qualified_pairs=4, complete=len(qualified) >= 4,
                                   continue_supported=len(qualified) >= 4 and ratio is not None and average > 0
                                   and ratio <= .85 and move["visible_letty"] >= ref["visible_letty"],
                                   stop_supported=len(qualified) >= 4 and ((ratio is not None and ratio >= 1.1)
                                   or move["visible_letty"] < ref["visible_letty"])))
    if len(qualified) >= 4:
        draws = np.random.default_rng(21772110).integers(len(qualified), size=(50_000, len(qualified)))
        totals = {arm: np.array([[pair[arm][k] for k in ("stage1_deaths", "stage1_native_ticks")]
                                 for pair in qualified])[draws].sum(axis=1) for arm in ("reference", "movement")}
        death_ref, exposure_ref = totals["reference"].T
        death_move, exposure_move = totals["movement"].T
        valid = death_ref > 0
        bootstrap = np.quantile(paired_delta[draws].mean(axis=1), [.025, .975]).tolist()
        study["paired_bootstrap"] = dict(samples=len(draws), mean_stage1_tick_delta_95pct=bootstrap,
                                         undefined_death_rate_ratio_samples=int((~valid).sum()))
        if valid.any():
            ratios = death_move[valid] * exposure_ref[valid] / (death_ref[valid] * exposure_move[valid])
            study["paired_bootstrap"]["defined_death_rate_ratio_95pct"] = np.quantile(ratios, [.025, .975]).tolist()
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "movement", "original", "template", "repo", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("studies", type=Path, nargs="+")
    args = parser.parse_args()
    registries, pairs = scan(args.studies, {"reference": args.reference, "movement": args.movement},
                             args.original, args.template, args.repo)
    study = summarize(registries, pairs)
    args.output.write_text(json.dumps(study, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in study.items() if k != "individual_pairs"}), flush=True)


if __name__ == "__main__":
    main()
