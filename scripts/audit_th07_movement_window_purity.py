"""Separate exact four-tick timing from authentic outcomes in an original movement pilot."""

import argparse
from pathlib import Path

from scripts.score_th07_held_practice import load, save
from scripts.score_th07_stage1_movement_native import paired
from scripts.th07_retail_fragment_intake import require, sha


def audit(study, output, *, protocol_sha256):
    protocol = study / "protocol.json"
    index = study / "independent-intake/index.json"
    final = study / "independent-results.json"
    scored = load(final)
    require(sha(protocol) == protocol_sha256 == scored["protocol_sha256"]
            and scored["index_sha256"] == sha(index) and load(index)["complete"], "Original scoring scope changed")
    roster = load(protocol)["lanes"]
    seeds = tuple(sorted({row["seed"] for row in roster}))
    arms = tuple(scored["arm_assigned_outcome_bounds"])
    exact, dispositions = [], []
    for file in load(index)["rows"]:
        receipt_path = index.parent / file["file"]
        require(sha(receipt_path) == file["sha256"], "Original scored receipt changed")
        row = load(receipt_path)
        seed, arm = row["seed"], row["arm"]
        entry = dict(seed=seed, arm=arm, physical_endpoint_verified=row["physical_endpoint_verified"],
                     qualified_at_registered_threshold=row["qualified"], all_nominal_four_tick_windows_exact=False)
        if "full_four_tick_windows" in row:
            full, pure, skipped = (row[key] for key in ("full_four_tick_windows", "pure_complete_windows", "skipped_decisions"))
            require(0 <= pure <= full and skipped >= 0, "Invalid independent exact-window accounting")
            entry.update(full_observed_windows=full, exact_in_mask_and_cadence=pure, nonexact_observed_windows=full-pure,
                         skipped_nominal_decisions=skipped, whole_stale_decisions=row["whole_stale_decisions"],
                         missing_native_slots=row["native_slots_missing"], exact_fraction=float(pure/(full+skipped)) if full+skipped else None)
            folder = study / "raw" / f"{seed}-{arm}"
            evidence = folder / "source-transfer.json"
            verified = folder / "verified.json"
            if verified.is_file():
                require(sha(evidence) == row["source_transfer_sha256"]
                        and sha(verified) == load(evidence)["member_sha256"]["verified.json"], "Original upstream verifier changed")
                upstream = load(verified)
                entry["upstream_agrees"] = (full, pure, skipped) == tuple(upstream[key] for key in (
                    "complete_windows", "strict_exact", "skipped_decisions"))
                entry["upstream_nonexact_examples"] = [dict(decision=j, native_tick=t, requested=req, actual=actual, skipped=gap)
                                                        for j, t, req, actual, gap in upstream["nonexact"]]
            if row["physical_endpoint_verified"] and row["qualified"] and full > 0 and pure == full and skipped == 0:
                entry["all_nominal_four_tick_windows_exact"] = True
                exact.append(row)
        dispositions.append(entry)
    sensitivity = paired(exact, arms=arms, seeds=seeds)
    endpoints = {arm: dict(stage2=sum(row["arms"][arm]["stage2_reached"] for row in sensitivity["paired_results"]),
                           ending=sum(row["arms"][arm]["ending"] for row in sensitivity["paired_results"])) for arm in arms}
    save(output, dict(role="held", protocol_sha256=protocol_sha256, independent_outcome_sha256=sha(final), rows=dispositions,
                      exact_fixed_four_tick_originals=len(exact), exact_fixed_four_tick_paired_sensitivity=sensitivity,
                      exact_paired_endpoints=endpoints,
                      definition=("Upstream qualification allows a small number of nonexact or skipped decisions. The exact-pair sensitivity "
                                  "requires every eligible full four-tick window exact and no skipped scheduled decisions in either arm. "
                                  "A duration shorter than four at the documented original endpoint is listed as a partial window "
                                  "by the native verifier and family-wide primary physical outcomes stay unchanged.")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--protocol-sha256", required=True)
    audit(**vars(cli.parse_args()))
