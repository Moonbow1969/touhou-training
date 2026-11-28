"""Render the recorded phase PPO optimizer and original Game Start pair metrics."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_bytes())


def run(fit, native, output):
    trial = read(fit)
    paired = read(native)["original_complete_pairs"]["paired_results"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    colors = ("#5e7386", "#63729d", "#355eaf")
    for attempt, color in zip(trial["attempts"], colors, strict=True):
        history = attempt["epochs"]
        axes[0].plot([e["epoch"] for e in history], [e["kl"] for e in history], marker="o", color=color,
                     label=f"LR {attempt['rate']:.4f}")
    axes[0].axhline(trial["target_kl"], color="#884841", linestyle="--", label="Target 0.004")
    axes[0].set(xlabel="PPO epoch", ylabel="Weighted movement KL to parent", title="A. Training-only rate ladder",
                xticks=(1, 2, 3), ylim=(0, .0048))
    axes[0].legend(frameon=False, loc="lower right")
    for row, marker in zip(paired, ("o", "s", "^", "D"), strict=True):
        arms = row["arms"]
        a, b = (arms[arm]["stage1_native_ticks"] for arm in ("parent", "ppo"))
        axes[1].plot((0, 1), (a, b), marker=marker, color="#8b5146", alpha=.79)
        axes[1].annotate(str(row["seed"]), (0, a), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8)
    axes[1].set(xlim=(-.45, 1.25), xticks=(0,1), xticklabels=("Frozen parent", "Phase PPO"), ylabel="Stage 1 native ticks",
                title="B. Original Normal Game Start · 4 exact pairs")
    axes[1].text(.95, .95, "Stage 2: 0/4 per arm", transform=axes[1].transAxes, ha="right", va="top", fontsize=9)
    for axis in axes:
        axis.grid(axis="y", alpha=.19)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=176)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "native", "output"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
