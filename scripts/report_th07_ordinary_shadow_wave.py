"""Aggregate all assigned same-parent ordinary Stage 1 camera witnesses."""

import argparse
from pathlib import Path
import struct

import numpy as np

from scripts.diagnose_th07_shadow_policy_sensitivity import audit
from scripts.score_th07_held_practice import load, save
from scripts.score_th07_ordinary_shadow import records, run
from scripts.th07_retail_fragment_intake import require, sha


SEEDS = tuple(range(21770602,21770608))
FOLLOWUP = tuple(range(21770608,21770612))
BOOTSTRAPS = 5000


def contact_ticks(folder):
    original = folder/"record-stage1.bin"
    if not original.is_file():
        return []
    stage = original.read_bytes()
    require(len(stage) >= 48 and (len(stage)-44)%4 == 0, "Truncated original Stage 1")
    events = [mask for _,mask in struct.iter_unpack("<HH", stage[44:])]
    return [commit-15 for commit in range(16,len(events)) if events[commit]&4 and events[commit-15]&2]


def one(study, expected, parent, lane):
    seed = lane["seed"]
    score = study/f"shadow-{seed}-result.json"
    sensitivity = study/f"shadow-{seed}-sensitivity.json"
    run(study,expected,seed)
    audit(study,parent,sensitivity,seed=seed)
    frames = load(score)
    effects = load(sensitivity)
    raw = study/"raw"/f"{seed}-parent"
    nearby = contact_ticks(raw) if frames["exact_original_controls"] else []
    actual = {row["native_tick"]:row["joint_action_total_variation"] for row in effects["rows"]}
    eligible_risk = [tick for tick in range(lane["shadow_arm_tick"]+8, lane["shadow_arm_tick"]+121, 4)
                     if any(1 <= t-tick <= 120 for t in nearby)]
    risk = [actual[tick] for tick in eligible_risk if tick in actual]
    finish = load(raw/"verified.json") if (raw/"verified.json").is_file() else {}
    playable_stages = (sorted({int(row["stage"]) for row in records(raw/"native-input.csv")
                               if int(row["flags"])&4 and not int(row["retry"])})
                       if frames["exact_original_controls"] else None)
    stage1_end = finish.get("stage1_native_ticks")
    temporal_clock_reached = (sum(tick <= stage1_end for tick in range(
        lane["shadow_arm_tick"]+8,lane["shadow_arm_tick"]+121,4,
    )) if stage1_end is not None else None)
    return dict(seed=seed, host=lane["host"], arm_tick=lane["shadow_arm_tick"], physical=frames["physical_sources"],
                exact_gameplay=frames["exact_original_controls"], stage1_native_ticks=stage1_end,
                stage1_deaths=finish.get("stage1_deaths"), terminal_stock=finish.get("terminal_stock"),
                actual_bombs=finish.get("actual_bombs"),
                stage2=2 in playable_stages if playable_stages is not None else None,
                compared_gray=frames["compared_windows"], different_gray=frames["different_gray_windows"],
                gray_unknown=frames["unavailable_windows"],
                temporal_expected=effects["registered_temporal_windows"], temporal_known=effects["exact_paired_inputs"],
                temporal_clock_reached=temporal_clock_reached,
                sum_joint_tv=sum(actual.values()), near_contact_expected=len(eligible_risk),
                near_contact_known=len(risk), near_contact_sum_joint_tv=sum(risk),
                source_sha256=sha(raw/"source-transfer.json"), score_sha256=sha(score),
                policy_sensitivity_sha256=sha(sensitivity))


def bootstrap(rows):
    random = np.random.default_rng(21770600)
    hosts = sorted({row["host"] for row in rows})
    lower,upper = np.zeros(BOOTSTRAPS),np.zeros(BOOTSTRAPS)
    count = 0
    for host in hosts:
        roster = [row for row in rows if row["host"]==host]
        indices = random.integers(len(roster),size=(BOOTSTRAPS,len(roster)))
        values = np.asarray([row["sum_joint_tv"] for row in roster])
        unknown = np.asarray([row["temporal_expected"]-row["temporal_known"] for row in roster])
        lower += values[indices].sum(axis=1)
        upper += (values+unknown)[indices].sum(axis=1)
        count += sum(row["temporal_expected"] for row in roster)
    return [float(np.quantile(lower/count,.025)),float(np.quantile(upper/count,.975))]


def summarize(study, registration, parent):
    require(sha(study/"protocol.json") == registration, "The prospectively enrolled wave changed")
    plan = load(study/"protocol.json")
    lanes = plan["lanes"]
    observed_ids = tuple(sorted(row["seed"] for row in lanes))
    require(observed_ids in (SEEDS,FOLLOWUP), "Original wave roster incomplete")
    rows = [one(study, registration, parent, lane) for lane in lanes]
    size = sum(row["temporal_expected"] for row in rows)
    known = sum(row["temporal_known"] for row in rows)
    total = sum(row["sum_joint_tv"] for row in rows)
    reached = (sum(row["temporal_clock_reached"] for row in rows)
               if all(row["temporal_clock_reached"] is not None for row in rows) else None)
    gray_known = sum(row["compared_gray"] for row in rows)
    gray_expected = 30*len(rows)
    gray_changed = sum(row["different_gray"] for row in rows)
    risk_known = sum(row["near_contact_known"] for row in rows)
    risk_expected = sum(row["near_contact_expected"] for row in rows)
    risk_total = sum(row["near_contact_sum_joint_tv"] for row in rows)
    bounds = bootstrap(rows)
    result = dict(protocol_sha256=registration, originals=rows, exact_originals=sum(row["exact_gameplay"] for row in rows),
                  gray_compared=gray_known, gray_different=gray_changed,
                  gray_expected=gray_expected,
                  gray_disagreement_bounds=[gray_changed/gray_expected,
                                           (gray_changed+gray_expected-gray_known)/gray_expected],
                  temporal_expected=size, temporal_known=known, mean_joint_tv_observed=total/known if known else None,
                  joint_tv_bounds_all_registered=[total/size, (total+size-known)/size],
                  temporal_decisions_at_reached_clocks=reached,
                  conditional_on_reached_clock_bounds=[total/reached,(total+reached-known)/reached] if reached else None,
                  joint_tv_source_bootstrap95_envelope=bounds,
                  near_contact_originals=sum(row["near_contact_known"]>0 for row in rows),
                  near_contact_expected=risk_expected, near_contact_known=risk_known,
                  near_contact_mean_tv=risk_total/risk_known if risk_known else None,
                  near_contact_bounds=[risk_total/risk_expected,
                                       (risk_total+risk_expected-risk_known)/risk_expected] if risk_expected else None,
                  primary_assessment="Frozen actor action sensitivity to the camera. Original gameplay used recorded legacy frames.")
    if gray_expected == 180:
        result["gray_disagreement_bounds_over_180"] = result["gray_disagreement_bounds"]
    save(study/"phase-wave-result.json",result)
    print(result["gray_compared"],result["gray_different"],result["mean_joint_tv_observed"],
          result["joint_tv_source_bootstrap95_envelope"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    cli.add_argument("registration")
    cli.add_argument("parent",type=Path)
    summarize(**vars(cli.parse_args()))
