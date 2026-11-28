"""Render native branch outcome estimates and loss curves by held original credit."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(report, admission, output):
    result = json.loads(report.read_bytes())
    evidence = json.loads(admission.read_bytes())
    clocks = {anchor["credit_id"]: anchor["anchor_tick"] for anchor in evidence["anchors"]}
    folds = result["folds"]
    figure, (value, learning) = plt.subplots(1, 2, figsize=(11.4, 4.6), layout="constrained")
    x = np.arange(len(folds))
    series = (
        ("Measured free parent", [f["free_parent_observed_mean"] for f in folds], "#526D92"),
        ("Parent with same commitment", [f["visual_relative"]["parent_same_intervention_value"] for f in folds], "#9CA7A6"),
        ("Learned same commitment", [f["visual_relative"]["candidate_value"] for f in folds], "#007879"),
    )
    for i, (label, estimates, color) in enumerate(series):
        cells = value.bar(x + (i - 1) * .24, estimates, width=.22, label=label, color=color)
        value.bar_label(cells, fmt="%.1f", padding=2, fontsize=7)
    ticks = [f"{f['held_credit']}\nt={clocks[f['held_credit']]:,}" for f in folds]
    value.set(title="Held original branch evidence", xticks=x, xticklabels=ticks,
              ylabel="Contact-free native ticks through H160", ylim=(0, 182))
    for row in folds:
        records = row["curves"]
        learning.plot([q["update"] for q in records], [q["objective"] for q in records],
                      marker="o", label=str(row["held_credit"]))
    learning.set(title="Leave-one-credit training", xlabel="Optimizer update", ylabel="Objective")
    for panel in (value, learning):
        panel.set_axisbelow(True)
        panel.grid(axis="y", alpha=.25)
        panel.spines[["top", "right"]].set_visible(False)
        panel.legend(frameon=False, fontsize=8)
    figure.savefig(output, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "admission", "output"):
        cli.add_argument(key, type=Path)
    plot(**vars(cli.parse_args()))
