"""Plot the original Lingering Cold phase comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ARMS = ("parent", "boss-ppo")
ARM_TITLES = ("Frozen parent", "Phase PPO")
RGB_ARMS = ("parent-hud", "boss-hud-ppo")
RGB_ARM_TITLES = ("Frozen HUD parent", "RGB phase PPO")
BOMB_ARMS = ("parent-hud", "bomb-only-ppo")
BOMB_ARM_TITLES = ("Frozen HUD parent", "Bomb-only PPO")
COLORS = ("#285F86", "#A54D3C")
ORDINAL_LABELS = ("ID3 seen", "Reached Sub39", "Reached ID7", "Stage Clear")


def plot(source, target, rgb=False, bomb_only=False):
    result = json.loads(source.read_bytes())
    observed = result["primary_original_phase_count_known_pairs"]
    strict = result["strict_control_sensitivity"]
    pairs = observed["pairs_detail"]
    names = BOMB_ARMS if bomb_only else RGB_ARMS if rgb else ARMS
    titles = BOMB_ARM_TITLES if bomb_only else RGB_ARM_TITLES if rgb else ARM_TITLES
    figure, (ordinal, count) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw={"width_ratios": [1.2, 1.]})
    labels = []
    for i, row in enumerate(pairs):
        labels.append(str(row["seed"])[-3:])
        color = "#4C8C60" if row["delta"] > 0 else "#AE594D" if row["delta"] < 0 else "#9CAAB4"
        offset = .12 if row["delta"] == 0 else 0
        ordinal.plot([row["parent"], row["candidate"]], [i-offset, i+offset], color=color, linewidth=2.2)
        ordinal.scatter(row["parent"], i-offset, marker="o", facecolor=COLORS[0], edgecolor="white", linewidth=.9, s=64, zorder=3)
        ordinal.scatter(row["candidate"], i+offset, marker="s", facecolor=COLORS[1], edgecolor="white", linewidth=.9, s=52, zorder=4)
    ordinal.set(xlim=(-.32, 3.32), xticks=range(4), xticklabels=ORDINAL_LABELS, ylim=(len(pairs) - .5, -.5),
                yticks=range(len(labels)), yticklabels=labels, ylabel="Controller seed suffix",
                title=f"Original phase by matched start · {len(pairs)} pairs")
    ordinal.tick_params(axis="x", rotation=14)
    xs = np.arange(3)
    for i, (arm, name, color) in enumerate(zip(names, titles, COLORS, strict=True)):
        position = xs + (i - .5) * .29
        values = observed["arms"][arm]["phase_ordinal_counts"]
        height = [sum(n for phase, n in values.items() if int(phase) >= level) for level in (1, 2, 3)]
        count.bar(position, height, width=.28, color=color, label=name)
        for x, y in zip(position, height, strict=True):
            count.text(x, y + .13, str(y), ha="center", va="bottom", fontsize=10, color=color)
    count.set(xticks=xs, xticklabels=ORDINAL_LABELS[1:], ylim=(0, max(1, len(pairs) + 1.35)),
              ylabel="Original runs", title="Cumulative native phase progress")
    count.legend(frameon=False, loc="upper right")
    ordinal.grid(axis="x", color="#E2E8ED")
    count.grid(axis="y", color="#E2E8ED", zorder=0)
    for axes in (ordinal, count):
        axes.spines[["top", "right"]].set_visible(False)
        axes.title.set_fontsize(11)
    experiment = "Bomb-only holdout" if bomb_only else "phase-training holdout"
    figure.suptitle(f"TH07 Normal · Lingering Cold {experiment}", x=.065, ha="left", fontweight="bold", fontsize=16)
    mean = observed["candidate_minus_parent_mean"]
    limits = observed["paired_bootstrap_percentile_95"]
    note = (f"Mean PPO − parent phase score {mean:+.3f} (95% paired interval {limits[0]:+.3f} to {limits[1]:+.3f}). "
            if mean is not None else "")
    figure.text(.065, .023, note + f"Original clears require the Stage Clear tally. Strict comparison has {strict['pairs']} pairs.",
                fontsize=9, color="#4B555F")
    figure.subplots_adjust(left=.095, right=.97, top=.80, bottom=.24, wspace=.38)
    figure.savefig(target, dpi=185, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    variant = cli.add_mutually_exclusive_group()
    variant.add_argument("--rgb", action="store_true")
    variant.add_argument("--bomb-only", action="store_true")
    args = cli.parse_args()
    plot(args.source, args.target, rgb=args.rgb, bomb_only=args.bomb_only)
