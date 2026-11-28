"""Plot the matched TH07 history diagnostic and probability errors."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.th07_retail_fragment_intake import require, sha
from scripts.train_th07_direction_safety import load


METHODS = (
    ("adjacent", "Adjacent", "#225f68"),
    ("history", "Lags 4, 12, 28", "#417854"),
    ("direction_prior", "Direction prior", "#bd6546"),
)


def render(report, output):
    fig = plt.figure(figsize=(max(9, len(report["folds"]) * 1.3), 6.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(3, 2))
    rank, brier, log_loss = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    fig.patch.set_facecolor("#fbfaf7")
    for ax in (rank, brier, log_loss):
        ax.set_facecolor("#fbfaf7")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.3)
        ax.set_axisbelow(True)
    folds = report["folds"]
    x = np.arange(len(folds))
    width = .24
    for offset, (method, title, color) in enumerate(METHODS, start=-1):
        accuracy = [row["methods"][method]["pair_accuracy"] for row in folds]
        active = np.array([value is not None for value in accuracy])
        rank.bar(x[active] + offset * width, [value for value in accuracy if value is not None],
                 width * .93, color=color, label=title)
    rank.axhline(.5, color="#5d625e", ls="--", lw=1, label="Chance")
    rank.set(xticks=x, xticklabels=[str(row["source_group"]) for row in folds], ylim=(0, 1.06),
             ylabel="Safe–miss pair rank accuracy", title="Same original-source folds and visual capacity")
    for index, row in enumerate(folds):
        if row["methods"]["adjacent"]["pair_accuracy"] is None:
            rank.text(index, .15, "One class", ha="center", fontsize=8, color="#555953")
    rank.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncols=4, frameon=False)
    for ax, field, title in ((brier, "brier", "Brier score"), (log_loss, "negative_log_likelihood", "Log loss")):
        scores = [report["macro_h64_calibration"][method][field] for method, _, _ in METHODS]
        bars = ax.bar(range(3), scores, color=[color for _, _, color in METHODS], width=.64)
        ax.bar_label(bars, labels=[f"{score:.3f}" for score in scores], padding=3)
        ax.set(xticks=range(3), xticklabels=[name for _, name, _ in METHODS], ylim=(0, 1.2 * max(scores)),
               title=f"{title} across all original sources")
    fig.suptitle(f"TH07 original image history · {report['eligible_originals']} TRAIN states", fontsize=17, fontweight="bold")
    fig.savefig(output, dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require(sha(args.report) == args.report_sha256, "Frozen image-history report changed")
    data = load(args.report)
    require(data["schema"] == "th07-native-direction-history-v1" and data["fit_performed"],
            "Image-history figure requires an actual qualified source comparison")
    render(data, args.output)
