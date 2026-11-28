"""Plot grouped TH07 TRAIN ranking and original miss counts from a sealed fit."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.th07_retail_fragment_intake import require, sha
from scripts.train_th07_direction_safety import HORIZON, SCHEMA, load


def render(report, output):
    folds = report["folds"]
    outcomes = report["source_outcomes"]
    seeds = [str(fold["original_source_group"]) for fold in folds]
    x = np.arange(len(seeds))
    fig, (ranking, survival) = plt.subplots(2, 1, figsize=(max(8, len(seeds) * 1.1), 6.8), sharex=True,
                                            height_ratios=(3, 2), layout="constrained")
    fig.patch.set_facecolor("#fbfaf7")
    for ax in (ranking, survival):
        ax.set_facecolor("#fbfaf7")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#deddd8", alpha=.6)
        ax.set_axisbelow(True)
    width = .22
    for offset, field, title, color in ((-1, "model_pair_accuracy", "Visual hazard", "#225f68"),
                                         (0, "prior_pair_accuracy", "Direction-only prior", "#b26040"),
                                         (1, "parent_pair_accuracy", "Frozen parent", "#85827c")):
        select = np.array([fold[field] is not None for fold in folds])
        values = [fold[field] for fold in folds if fold[field] is not None]
        bars = ranking.bar(x[select] + offset * width, values, width * .90, label=title, color=color)
        ranking.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=2, fontsize=8)
    for coord, fold in zip(x, folds, strict=True):
        if fold["model_pair_accuracy"] is None:
            ranking.text(coord, .15, "One label class", ha="center", fontsize=9, color="#575b57")
    ranking.axhline(.5, color="#5b605d", linestyle="--", linewidth=1, label="Chance")
    ranking.set(ylim=(0, 1.09), ylabel="Correct safe–miss rankings", title="Leave one original TRAIN source out")
    ranking.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.05), ncols=4, fontsize=9)

    short, delayed, still_alive = [], [], []
    for seed in seeds:
        directions = [row for outcome in outcomes if str(outcome["source_group"]) == seed for row in outcome["directions"]]
        early = sum(d["first_native_miss_relative_tick"] is not None and d["first_native_miss_relative_tick"] <= HORIZON
                    for d in directions)
        late = sum(d["first_native_miss_relative_tick"] is not None and HORIZON < d["first_native_miss_relative_tick"] <= 160
                   for d in directions)
        short.append(early / len(directions))
        delayed.append(late / len(directions))
        still_alive.append(sum(d["first_native_miss_relative_tick"] is None and d["observed_native_ticks"] >= 160
                               for d in directions) / len(directions))
    survival.bar(x, short, width=.59, color="#a8423f", label="Miss by 64")
    survival.bar(x, delayed, width=.59, bottom=short, color="#d39a53", label="Miss on updates 65–160")
    survival.bar(x, still_alive, width=.59, bottom=np.array(short) + delayed, color="#6c9e91", label="Alive at 160")
    survival.set(xticks=x, xticklabels=seeds, ylim=(0, 1), ylabel="Fraction of directions", xlabel="Original source seed")
    survival.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.22), ncols=3, fontsize=9)
    count = report["admitted_snapshots"]
    fig.suptitle(f"TH07 native direction risk · {count} TRAIN states", fontsize=17, fontweight="bold")
    fig.savefig(output, dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require(sha(args.report) == args.report_sha256, "Frozen grouped diagnostic changed")
    report = load(args.report)
    require(report["schema"] == SCHEMA and report["fit_performed"] and "prior_pair_accuracy" in report["mixed_source_macro"],
            "A fixed direction-prior comparator and actual TRAIN fit are required")
    render(report, args.output)
