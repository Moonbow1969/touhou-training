"""Plot the independent TH07 original movement pilot, including unknown starts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.score_th07_held_practice import load
from scripts.th07_retail_fragment_intake import require, sha


def plot(result, intake, output, *, common_prefix=None, purity_report=None):
    report = load(result)
    records = {(r["seed"], r["arm"]): r for entry in load(intake)["rows"] if (r := load(intake.parent / entry["file"]))}
    seeds = sorted({seed for seed, _ in records})
    colors = ("#265E85", "#9B533D")
    enrolled = report["arm_assigned_outcome_bounds"]
    if "ppo" in enrolled and "parent" in enrolled:
        arms, labels, intervention = ("parent", "ppo"), ("Original parent", "Locomotion PPO"), "parent vs locomotion PPO"
    elif "ppo" in enrolled:
        arms, labels, intervention = ("persistence", "ppo"), ("Persistence SFT", "Locomotion PPO"), "locomotion PPO update"
    elif "persistence" in enrolled:
        arms, labels, intervention = ("parent", "persistence"), ("Parent", "Learned movement persistence"), "movement-persistence"
    else:
        arms, labels, intervention = ("parent", "movement"), ("Parent", "Movement head SFT"), "movement"
    fig, (progress, mechanism) = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1.0, 1.1]})
    for i, seed in enumerate(seeds):
        a, b = cases = [records[seed, arm].get("stage1_native_ticks") for arm in arms]
        if a is not None and b is not None:
            progress.plot(cases, [i, i], color="#99A5AE", linewidth=1.6, zorder=2)
        for j, (ticks, marker) in enumerate(zip(cases, ("o", "s"), strict=True)):
            offset = -.11 if j == 0 else .11
            if ticks is not None:
                progress.scatter(ticks, i + offset, marker=marker, s=59, color=colors[j], edgecolor="white",
                                 linewidth=.6, zorder=3, label=labels[j] if i == 0 else None)
            else:
                progress.text(.025, i + offset, f"{labels[j]} unknown", transform=progress.get_yaxis_transform(),
                              va="center", color=colors[j], fontsize=8)
    progress.set(xlabel="Last original Stage 1 tick", yticks=np.arange(len(seeds)), yticklabels=[str(s)[-3:] for s in seeds],
                 ylabel="Controller seed suffix", title="Original progress per assigned pair", ylim=(len(seeds)-.55, -.55))
    progress.legend(loc="lower center", bbox_to_anchor=(.5, -.30), ncol=2, frameon=False, fontsize=8)
    if common_prefix is None:
        human = report["matching_train_human_mechanism_reference"]["first_384_after_original_Letty"]
        series = [human["actual_native_counts"]] + [report["native_switch_and_dwell"][arm]["aligned_native_word_totals"] for arm in arms]
        mechanism_title = "First 384 ticks after visible Letty name"
    else:
        native = load(common_prefix)
        require(native["study_result_sha256"] == sha(result), "Common original route prefix differs from the displayed outcomes")
        series = [native["human_reference"]["slot_counts"]] + [native["by_arm"][arm]["slot_counts"] for arm in arms]
        first, last = native["intervals"]["first_tick"], native["intervals"]["last_tick"]
        mechanism_title = f"Original controls on common ticks {first}–{last}"
    series_labels = ("Human TRAIN replay", *labels)
    x = np.arange(3)
    for i, (s, label, shade) in enumerate(zip(series, series_labels, ("#38806A", *colors), strict=True)):
        values = [s.get(k, 0)/s[n] if s.get(n) else np.nan for k, n in (
            ("shooting", "native_words"), ("movement", "native_words"), ("direction_changes", "adjacent_words"))]
        at = x + (i-1) * .23
        mechanism.bar(at, 100 * np.array(values), width=.21, label=label, color=shade)
    mechanism.set(ylim=(0, 116), ylabel="Percent of native slots", xticks=x,
                  xticklabels=("Shoot held", "Moving", "Direction changed"), title=mechanism_title)
    mechanism.legend(loc="upper center", frameon=False, fontsize=8, ncol=3)
    for axis in (progress, mechanism):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="x" if axis is progress else "y", color="#DCE4EB", linewidth=.7)
        axis.set_axisbelow(True)
    fig.suptitle(f"TH07 Normal · Original Game Start {intervention} pilot", x=.075, ha="left", fontsize=16, weight="bold")
    text = f"{report['physical_endpoints']}/8 true endpoints · {report['original_complete_pairs']['pairs']}/4 complete pairs · "
    if purity_report is None:
        text += f"{report['strict_paired_sensitivity']['pairs']} strict pairs. Missing glyph leaves boss entry unknown."
    else:
        purity = load(purity_report)
        require(purity["independent_outcome_sha256"] == sha(result), "Timing sensitivity does not match the original outcome report")
        exact = purity["exact_fixed_four_tick_paired_sensitivity"]["pairs"]
        text += f"{exact} pairs with all complete four-tick windows exact and no skipped decisions."
    fig.text(.076, .022, text, fontsize=9, color="#4B555F")
    fig.subplots_adjust(left=.10, right=.975, top=.83, bottom=.24, wspace=.36)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("result", "intake", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--common-prefix", type=Path)
    cli.add_argument("--purity-report", type=Path)
    plot(**vars(cli.parse_args()))
