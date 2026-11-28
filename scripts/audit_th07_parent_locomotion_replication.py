"""Combine independently verified TH07 original-parent PPO pilots after separate closure."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.score_th07_held_practice import load, paired_comparison, save
from scripts.score_th07_nonspell2_held import arm_clear
from scripts.score_th07_stage1_movement_native import (
    PARENT_LOCOMOTION_ARMS, PARENT_LOCOMOTION_CONFIRMATION_SEEDS, PARENT_LOCOMOTION_MODELS,
    PARENT_LOCOMOTION_SEEDS, paired,
)
from scripts.th07_retail_fragment_intake import require, sha


ARMS = PARENT_LOCOMOTION_ARMS
PILOT_SHA256 = "cbdf64c2e7d0d4af0d43bd4062b60ee6f0b29c5621ec2a46db0c900b56b0a723"
CONFIRMATION_SHA256 = "c22724219a6f2274f07c390dfa2c1f27589aac06c018b82fba53d016f405fde3"


def verified_study(root, protocol_sha, seeds):
    protocol, result, purity, common, index = (root / name for name in (
        "protocol.json", "independent-results.json", "independent-window-purity.json", "independent-common-prefix.json",
        "independent-intake/index.json"))
    require(sha(protocol) == protocol_sha, "A frozen original roster changed")
    plan, scored, fixed, prefix, entries = map(load, (protocol, result, purity, common, index))
    result_sha = sha(result)
    require(plan["role"] == scored["role"] == fixed["role"] == entries["role"] == "held"
            and scored["protocol_sha256"] == fixed["protocol_sha256"] == prefix["protocol_sha256"] == protocol_sha
            and entries["complete"] and scored["index_sha256"] == sha(index)
            and fixed["independent_outcome_sha256"] == prefix["study_result_sha256"] == result_sha,
            "Outcome, purity and common exposure do not bind their prospectively assigned game starts")
    enroll = {(row["seed"], row["arm"]): row for row in plan["lanes"]}
    require(set(enroll) == {(seed, arm) for seed in seeds for arm in ARMS} and len(plan["lanes"]) == len(enroll),
            "Missing or reused held assignment")
    clocks = {(row["seed"], row["arm"]): row for row in fixed["rows"]}
    rows = []
    for item in entries["rows"]:
        raw = index.parent / item["file"]
        require(sha(raw) == item["sha256"], "Indexed receipt changed")
        row = load(raw)
        key = row["seed"], row["arm"]
        lane = enroll[key]
        require(row["role"] == lane["role"] == "held" and row["protocol_sha256"] == protocol_sha
                and row["sha256"] == lane["sha256"] == PARENT_LOCOMOTION_MODELS[ARMS.index(row["arm"])]
                and lane["budget_ms"] == 1500 and lane["native_rank"] == 1,
                "Protocol, exact model or control timing changed between original cohorts")
        rows.append(dict(row, host=lane["host"], exact_nominal_control=clocks[key]["all_nominal_four_tick_windows_exact"]))
    require(len(rows) == len(enroll) and len({(r["seed"], r["arm"]) for r in rows}) == len(enroll), "Duplicate disposition")
    metadata = {}
    for seed in seeds:
        same = [row for row in plan["lanes"] if row["seed"] == seed]
        require(len({(row["host"], tuple(row["physical_cpu_ids"])) for row in same}) == 1,
                "The two original arms do not share their enrolled host/CPU lane")
        metadata[seed] = dict(host=same[0]["host"], first_arm=same[0]["arm"])
    return dict(plan=plan, rows=rows, metadata=metadata, prefix=prefix,
                fingerprint=dict(protocol_sha256=protocol_sha, outcome_sha256=result_sha, purity_sha256=sha(purity),
                                 common_exposure_sha256=sha(common), intake_sha256=sha(index)))


def comparison(rows, seeds):
    selected = [r for r in rows if r["seed"] in seeds]
    completed = [r for r in selected if r["physical_endpoint_verified"]]
    resource = [dict(r, first_loss_elapsed_ticks=r["death_events"][0]["tick"] if r["death_events"] else None)
                for r in completed if "playable_native_ticks" in r and "requested_bomb_decisions" in r]
    by_arm = {}
    for arm in ARMS:
        known = [row for row in completed if row["arm"] == arm]
        outcomes = {}
        for event in ("stage2_reached", "ending"):
            observed = sum(row[event] for row in known)
            outcomes[event] = dict(known_endpoint_arms=arm_clear(observed, len(known)),
                                   counts_all_assigned_bounds=[observed, observed + len(seeds) - len(known)])
        by_arm[arm] = dict(assigned=len(seeds), known_endpoints=len(known), outcomes=outcomes,
                           verified_letty_name=sum(bool(row.get("letty_name_witness")) for row in known),
                           actually_begun=sum(row["actual_gameplay"] for row in selected if row["arm"] == arm))
    all_pairs = paired(completed, arms=ARMS, seeds=seeds)
    pure = paired([r for r in completed if r["exact_nominal_control"]], arms=ARMS, seeds=seeds)
    return dict(registered_pairs=len(seeds), complete_endpoints=len(completed), assigned_by_arm=by_arm,
                unknown_slots=[f"{r['seed']}-{r['arm']}" for r in selected if not r["physical_endpoint_verified"]],
                all_known_pairs=all_pairs, exact_nominal_control_pairs=pure,
                native_resources=paired_comparison(resource, registered_seeds=seeds, bootstrap_seed=seeds[0]-1, arms=ARMS))


def combine(pilot, confirmation, output):
    first = verified_study(pilot, PILOT_SHA256, PARENT_LOCOMOTION_SEEDS)
    fresh = verified_study(confirmation, CONFIRMATION_SHA256, PARENT_LOCOMOTION_CONFIRMATION_SEEDS)
    shared_fields = ("role", "locomotion_fit_sha256", "original_rank", "starting_spares", "starting_bombs", "continues", "host_asset_sha256")
    require(all(first["plan"][key] == fresh["plan"][key] for key in shared_fields)
            and fresh["plan"]["independent_confirmation"] is True
            and not set(first["metadata"]) & set(fresh["metadata"]),
            "Replication must use fresh control seeds under the exact same runtime, game and model")
    metadata = first["metadata"] | fresh["metadata"]
    seeds = tuple(sorted(metadata))
    rows = first["rows"] + fresh["rows"]
    by_host, by_order = defaultdict(list), defaultdict(list)
    for seed in seeds:
        by_host[metadata[seed]["host"]].append(seed)
        by_order[metadata[seed]["first_arm"]].append(seed)
    prefix_scope = ("intervals", "reference_index_sha256", "reference_exact_author_count")
    require(all(first["prefix"][key] == fresh["prefix"][key] for key in prefix_scope),
            "The common physical early interval or its example source changed")
    early = {}
    for arm in ARMS:
        counts = Counter()
        for source in (first, fresh):
            counts.update(source["prefix"]["by_arm"][arm]["slot_counts"])
        early[arm] = dict(counts=counts, movement_fraction=counts["movement"]/counts["native_words"] if counts["native_words"] else None,
                          direction_switch_fraction=counts["direction_changes"]/counts["adjacent_words"] if counts["adjacent_words"] else None)
    report = dict(role="held", model_sha256=dict(zip(ARMS, PARENT_LOCOMOTION_MODELS, strict=True)),
                  pilot=first["fingerprint"], confirmation=fresh["fingerprint"],
                  assignment_metadata=metadata, pilot_only=comparison(rows, PARENT_LOCOMOTION_SEEDS),
                  independent_confirmation_only=comparison(rows, PARENT_LOCOMOTION_CONFIRMATION_SEEDS),
                  pooled_descriptive=comparison(rows, seeds),
                  pooled_by_host={host: comparison(rows, tuple(group)) for host, group in by_host.items()},
                  pooled_by_enrollment_first_arm={arm: comparison(rows, tuple(group)) for arm, group in by_order.items()},
                  pooled_early_native_control=dict(interval=first["prefix"]["intervals"], by_arm=early,
                      human_reference=first["prefix"]["human_reference"], human_reference_is_same_train_cohort=True),
                  analysis_scope=("The new four pairs are the independent confirmation. The pooled eight include the original pilot. "
                                  "Host and order analyses are descriptive and small. Original RNG is uncontrolled. Exact-control "
                                  "sensitivity subsets are defined after timing, and cannot override the all-known endpoint analysis."))
    save(output, report)


def render(source, output):
    import matplotlib.pyplot as plt

    final = load(source)
    fig, (pairs, effects) = plt.subplots(1, 2, figsize=(11.3, 4.4), gridspec_kw={"width_ratios": [1.22, 1.0]})
    cohort_labels = ("Pilot", "Confirmation", "Both cohorts")
    sections = [final[key]["all_known_pairs"] for key in ("pilot_only", "independent_confirmation_only", "pooled_descriptive")]
    paint = ("#2D6886", "#A84C3F")
    for j, section in enumerate(sections[:2]):
        for i, pair in enumerate(section["paired_results"]):
            y = 4 * j + i
            left, right = (pair["arms"][arm]["stage1_native_ticks"] for arm in ARMS)
            if left is not None and right is not None:
                pairs.plot([left, right], [y, y], color="#A2ADB6", linewidth=1.6)
                for x, marker, shade in zip((left, right), ("o", "s"), paint, strict=True):
                    pairs.scatter(x, y, marker=marker, color=shade, linewidths=.7, edgecolors="white", s=52, zorder=3)
    pairs.set_yticks([4 * j + i for j, case in enumerate(sections[:2]) for i in range(case["pairs"])],
                    [str(row["seed"])[-3:] for case in sections[:2] for row in case["paired_results"]])
    pairs.axhline(3.5, color="#CCD7DE", linewidth=.9)
    pairs.set(xlabel="Stage 1 last native tick", ylabel="Controller seed suffix", title="Complete original pairs", ylim=(7.6, -.6))
    for i, case in enumerate(sections):
        item = case["candidate_minus_parent"]["stage1_native_ticks"]
        if item["mean"] is not None:
            low, high = item["pair_bootstrap_95"]
            effects.hlines(i, low, high, color=paint[1], linewidth=2)
            effects.scatter(item["mean"], i, color=paint[1], s=49, zorder=4)
    effects.axvline(0, color="#8B99A5", linewidth=.8)
    effects.set(xlabel="PPO − parent Stage 1 ticks", yticks=np.arange(3), yticklabels=cohort_labels,
                title="Mean paired change and 95% interval", ylim=(2.6, -.6))
    for ax in (pairs, effects):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="x", color="#DFE7ED", linewidth=.7)
        ax.set_axisbelow(True)
    fig.suptitle("TH07 Normal · Original-parent PPO confirmation", x=.075, ha="left", fontsize=15, weight="bold")
    fig.text(.076, .015, "Blue circle: original parent. Red square: PPO. The pooled result includes the earlier pilot.", fontsize=9, color="#4C5863")
    fig.subplots_adjust(left=.09, right=.96, top=.80, bottom=.18, wspace=.40)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "confirmation", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--figure", type=Path)
    args = cli.parse_args()
    combine(args.pilot, args.confirmation, args.output)
    if args.figure is not None:
        render(args.output, args.figure)
