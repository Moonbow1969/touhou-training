"""Plot author-level paired replay NLL from immutable original-camera scores."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.score_th07_paired_camera import load
from scripts.th07_retail_fragment_intake import require, sha


def render(result, output):
    cases = [r for r in result["author_cases"] if r["heads"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True, layout="constrained")
    fig.patch.set_facecolor("#fbfaf7")
    y = np.arange(len(cases))
    for ax, key, title in zip(axes, ("movement", "focus"), ("Movement", "Focus"), strict=True):
        ax.set_facecolor("#fbfaf7")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.3)
        ax.set_axisbelow(True)
        ax.barh(y-.15, [r["heads"][key]["ordinary_nll"] for r in cases], height=.26, color="#255b67", label="Ordinary capture")
        ax.barh(y+.15, [r["heads"][key]["fenced_nll"] for r in cases], height=.26, color="#ae573e", label="Ordinal-fenced capture")
        ax.set(xlabel="NLL per matched target", title=title)
    axes[0].set(yticks=y, yticklabels=[f"{r['author']} ({r['paired_contexts']})" for r in cases])
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper right", frameon=False)
    n = result["paired_targets"]
    fig.suptitle(f"TH07 same-pass replay camera comparison · {n} signed targets", fontsize=17, fontweight="bold")
    fig.savefig(output, dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("result", type=Path)
    cli.add_argument("--result-sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require(sha(args.result) == args.result_sha256, "Frozen paired replay score changed")
    result = load(args.result)
    require(result["physical_roster_closed"] and result["evaluable_authors"] == 8, "Expected the exact eight-author diagnostic")
    render(result, args.output)
