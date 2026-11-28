"""Plot logged, author-held-out Focus cloning metrics."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(report, output):
    with report.open(encoding="utf-8") as stream:
        data = json.load(stream)
    names = ("parent", "marginal_prior", "intercept", "visual")
    labels = ("Parent", "Label prior", "Scalar calibration", "Visual residual")
    colors = ("#758290", "#b5aaa1", "#889977", "#235887")
    fig, (loss, rate) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    folds = data["folds"].values()
    for idx, (name, color) in enumerate(zip(names, colors, strict=True)):
        value = data["macro"][name]["all"]["nll"]
        loss.bar(idx, value, color=color, width=.64, alpha=.78)
        held_losses = [row["metrics"][name]["all"]["nll"] for row in folds]
        loss.scatter(idx + np.linspace(-.16, .16, len(held_losses)), held_losses, color="#24313d", s=18, zorder=2)
    loss.set(xticks=np.arange(4), xticklabels=labels, ylabel="Binary log loss",
             title="A. Held-out author Focus prediction")
    loss.tick_params(axis="x", labelrotation=12)
    widths = .14
    for idx, (name, label, color) in enumerate(zip(names, labels, colors, strict=True)):
        values = [100 * data["macro"][name][split]["mean_probability"] for split in ("early", "later")]
        rate.bar(np.arange(2) + (idx - 1.5) * widths, values, width=widths, color=color, label=label)
    labels_actual = [100 * data["macro"]["parent"][p]["expert_rate"] for p in ("early", "later")]
    rate.scatter(np.arange(2), labels_actual, color="#343234", marker="D", zorder=3, label="Human key rate")
    rate.set(xticks=(0, 1), xticklabels=("Ticks 0–1999", "Ticks 2000 onward"),
             ylabel="Focus (%)", title="B. Sampled Focus probability")
    rate.legend(frameon=False, fontsize=8)
    for axis in (loss, rate):
        axis.grid(axis="y", alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    fig.savefig(output, dpi=175)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    plot(**vars(parser.parse_args()))
