"""Plot the native whole-credit cadence screen and its physics audit."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARMS = ("m4", "m8", "m16")
COLORS = ("#4074a5", "#36977c", "#cc673a")


def plot(report, output):
    result = json.loads(report.read_bytes())
    verified = [row for row in result["cases"] if row.get("physical_endpoint_verified")]
    if not verified:
        raise ValueError("No physically verified original credit to plot")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), layout="constrained")
    fig.suptitle("TH07 Normal · Frozen policy movement cadence", fontsize=16, fontweight="bold")
    index = {arm: j for j, arm in enumerate(ARMS)}
    strict = set(result["strict_triplets"])
    for seed in {r["seed"] for r in verified}:
        group = sorted((r for r in verified if r["seed"] == seed), key=lambda row: index[row["arm"]])
        xs = [index[r["arm"]] for r in group]
        ys = [r["stage1_playable_native_ticks"] / 60 for r in group]
        axes[0].plot(xs, ys, color="#738196", alpha=.45 if seed in strict else .20, lw=1)
        for x, y, row in zip(xs, ys, group, strict=True):
            axes[0].scatter(x, y, edgecolors=COLORS[x], facecolors=COLORS[x] if row["eligible"] else "none",
                            s=40, zorder=3)
    axes[0].set(title="Original Stage 1 exposure", ylabel="Playable seconds at 60 Hz",
                xticks=range(3), xticklabels=("4 ticks", "8 ticks", "16 ticks"))
    axes[0].text(.02, .04, "Open marker · timing/control miss", transform=axes[0].transAxes,
                 color="#44546a", fontsize=8)
    totals = result["all_verified_physical"]
    xs = np.arange(4)
    fields = ("complete", "letty_verified", "stage2", "endings")
    for j, arm in enumerate(ARMS):
        axes[1].bar(xs + (j - 1) * .24, [totals.get(arm, {}).get(k, 0) for k in fields], .22,
                    color=COLORS[j], label=f"{4 << j} ticks")
    axes[1].set(title="Native progress funnel", ylabel="Original credits", xticks=xs,
                xticklabels=["Game\nendpoints", "Letty\nverified", "Stage 2", "Ending"])
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].axvline(1, color="#738196", lw=1.5)
    axes[2].axvline(.85, color="#738196", ls=":", lw=1.5)
    if result["strict_comparisons"]:
        for j, arm in enumerate(ARMS[1:]):
            row = result["strict_comparisons"][arm]
            low, high = row["bootstrap_95"]
            axes[2].hlines(j, low, high, color=COLORS[j + 1], lw=2)
            axes[2].plot(row["death_rate_ratio"], j, "o", color=COLORS[j + 1])
    axes[2].set(title=f"Stage 1 death rate · {len(strict)} strict triplets", xlabel="Rate ratio versus 4 ticks · 95% interval",
                yticks=[0, 1], yticklabels=["8 ticks", "16 ticks"], ylim=(-.55, 1.55))
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("output", type=Path)
    plot(**vars(cli.parse_args()))
