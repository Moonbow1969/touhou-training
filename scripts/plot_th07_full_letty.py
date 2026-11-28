"""Plot independently witnessed original Letty phases and first-loss survival by initial stock."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.score_th07_letty_full_horizon import PHASE_ORDER


SCENES = (
    ("letty-2-3", "2 spare, 3 Bombs", "#285F86"),
    ("letty-0-1", "0 spare, 1 Bomb", "#9A4E45"),
    ("letty-0-0", "0 spare, 0 Bombs", "#4B8155"),
)


def plot(source, target):
    study = json.loads(source.read_bytes())
    groups = study["preliminary_stage_entry_counts_by_stock"]
    figure, (phases, loss) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.26, 1.]})
    length = len(PHASE_ORDER) + 1
    latest_loss = 0
    for key, label, color in SCENES:
        group = groups[key]
        observed = group["phase_prefix_reach"]
        clear = group["verified_clears_all_assigned"]
        values = [observed[phase] for phase in PHASE_ORDER] + [clear["clears"]]
        fractions = [value / group["assigned"] for value in values]
        one_bomb = key == "letty-0-1"
        phases.plot(range(length), fractions, marker="s" if one_bomb else "o", color=color, linewidth=2.2,
                    linestyle="--" if one_bomb else "-", zorder=4 if one_bomb else 3,
                    markersize=4 if one_bomb else 7, label=f"{label} · {group['assigned']} assigned")
        survival = group["native_resources"]["kaplan_meier"]
        if not survival:
            continue
        latest_loss = max(latest_loss, survival[-1]["tick"])
        loss.step([0, *(point["tick"] for point in survival)], [1., *(point["survival"] for point in survival)],
                  where="post", linewidth=2.2, color=color)
        censored = [point for point in survival if point["censored"]]
        loss.scatter([point["tick"] for point in censored], [point["survival"] for point in censored],
                     color=color, marker="+", linewidths=1.3, s=55)
    phases.set(xticks=range(length), xticklabels=("First\nnonspell", "First\nspell", "Second\nnonspell", "Final\nspell", "Stage\nClear"),
               ylim=(-.035, 1.06), ylabel="Share of assigned originals", title="Independently witnessed phase progress")
    phases.yaxis.set_major_formatter(PercentFormatter(1))
    phases.legend(frameon=False, loc="upper right")
    loss.set(xlim=(0, min(15000, max(1000, 1.08 * latest_loss))), ylim=(-.035, 1.06), xlabel="Original playable ticks",
             ylabel="Probability of no first loss", title="First native loss by starting stock")
    for axes in (phases, loss):
        axes.grid(axis="y", color="#E2E8ED", linewidth=.7)
        axes.spines[["top", "right"]].set_visible(False)
        axes.title.set_fontsize(11)
    figure.suptitle("TH07 Normal · Full Letty encounter", x=.06, ha="left", fontweight="bold", fontsize=16)
    figure.text(.06, .032, "Phase progress uses successive original state witnesses. The low-stock phase curves overlap. "
                "First loss uses the original miss counter.",
                fontsize=9, color="#4B555F")
    figure.subplots_adjust(left=.085, right=.965, top=.81, bottom=.17, wspace=.42)
    figure.savefig(target, dpi=185, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    args = cli.parse_args()
    plot(args.source, args.target)
