"""Compare TH07's frozen Bomb propensity before native misses within original credits."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.audit_th07_normal_letty_reach import load
from scripts.th07_retail_fragment_intake import PARENT, camera_rows, require, sha, table


def audit(source, credits, release, destination):
    signed = load(source)
    members = load(release)["member_sha256"]
    require(signed["policy_sha256"] == PARENT and signed["source_release_sha256"] == sha(release),
            "Expected the established original Normal training capture cohort")
    rows = []
    for term in signed["rows"]:
        folder = credits / f"{term['seed']}-parent"
        trace_path, native_path, controls, applied = (folder / name for name in (
            "policy-trace.npz", "native-input.csv", "controls.csv", "applied.csv"))
        require(all(sha(path) == members[f"{folder.name}/{path.name}"]
                    for path in (trace_path, native_path, controls, applied)), "Original frozen Bomb inputs changed")
        with np.load(trace_path, allow_pickle=False) as trace:
            states = camera_rows(table(native_path), table(controls), table(applied), trace)
            pressed = trace["action"][:, 3]
            logged = trace["logp"][:, 3].astype(np.float64)
        require(np.all((pressed == 0) | (pressed == 1)) and np.all(np.isfinite(logged)) and np.all(logged <= 0),
                "The original Bomb head log probability is not Bernoulli")
        probabilities = np.where(pressed != 0, np.exp(logged), -np.expm1(logged))
        stocked = states["bombs"] > 0
        require(stocked.any(), "The signed original never had a usable Bomb in a camera state")
        proximity = np.zeros(len(states), dtype=bool)
        details = []
        for event in term["deaths"]:
            if event["prior_bombs"] <= 0:
                continue
            tick = event["tick"]
            indices = np.flatnonzero((states["tick"] < tick) & (states["tick"] >= tick - 32) & stocked)
            proximity[indices] = True
            details.append(dict(miss_tick=tick, prior_bombs=event["prior_bombs"], camera_count=len(indices),
                                bomb_mean=float(probabilities[indices].mean()) if len(indices) else None))
        other = stocked & ~proximity
        rows.append(dict(seed=term["seed"], misses_with_bombs=details, stocked_total=int(stocked.sum()),
                         risk_count=int(proximity.sum()), risk_total=float(probabilities[proximity].sum()),
                         other_count=int(other.sum()), other_total=float(probabilities[other].sum())))
    measured = [row for row in rows if row["risk_count"] and row["other_count"]]
    require(len(measured) >= 2, "Insufficient independently observed original misses with remaining stock")
    exposure = np.array([[row[key] for key in ("risk_total", "risk_count", "other_total", "other_count")] for row in measured])
    risk, n_risk, other, n_other = exposure.sum(0)
    rng = np.random.default_rng(21749100)
    draws = exposure[rng.integers(0, len(exposure), size=(20000, len(exposure)))].sum(1)
    grouped_ratio = (draws[:, 0] / draws[:, 1]) / (draws[:, 2] / draws[:, 3])
    summary = dict(scope="Exploratory original TRAIN cohort. Conditioning on observed misses does not identify danger policy for avoided deaths.",
                   source_resource_audit_sha256=sha(source), role="train", policy_sha256=PARENT,
                   credits=len(rows), credits_with_a_measured_stocked_miss=len(measured),
                   stocked_misses=sum(len(row["misses_with_bombs"]) for row in rows), input_rows=rows,
                   near_stocked_miss=dict(cameras=int(n_risk), mean_bomb_probability=risk/n_risk),
                   other_stocked_cameras_in_same_credits=dict(cameras=int(n_other), mean_bomb_probability=other/n_other),
                   ratio=float((risk/n_risk)/(other/n_other)),
                   credit_bootstrap_ci95=np.quantile(grouped_ratio, [.025,.975]).tolist())
    destination.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in (
        "stocked_misses", "near_stocked_miss", "other_stocked_cameras_in_same_credits", "ratio", "credit_bootstrap_ci95")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "credits", "release", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.source, args.credits, args.release, args.destination)
