"""Plot genuine full-Letty practice progression and stock-specific held outcomes."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.score_th07_held_practice import load
from scripts.score_th07_phase_locomotion_held import ARMS


def plot(result, output):
    report = load(result)
    pooled = report["pooled_all_verified"]
    stocks = list(report["by_stock"])
    labels = ("Sub38", "ID3", "Sub39", "ID7")
    order = ("nonspell1_sub38", "normal_spell1_id3", "nonspell2_sub39", "normal_final_spell_id7")
    names = ("Frozen parent", "Phase PPO")
    colors = ("#2B6383", "#A24C3D")
    fig, (phase, cleared) = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1.17, .93]})
    for i, arm in enumerate(ARMS):
        evidence = pooled["per_arm"][arm]
        counts = [evidence["phase_reach"][key] for key in order]
        counts.append(evidence["verified_practice_clears"]["clears"])
        points = np.arange(len(counts)) + (i-.5)*.28
        phase.bar(points, counts, width=.26, color=colors[i], label=f"{names[i]} ({evidence['known']}/{evidence['assigned']})")
        for x, y in zip(points, counts, strict=True):
            phase.text(x, y+.12, str(y), ha="center", color=colors[i], fontsize=9)
        pos = np.arange(len(stocks)) + (i-.5)*.28
        rates = [report["by_stock"][key]["per_arm"][arm]["verified_practice_clears"] for key in stocks]
        levels = [(r["fraction"] or 0)*100 for r in rates]
        cleared.bar(pos, levels, width=.26, color=colors[i])
        for x, y, rate in zip(pos, levels, rates, strict=True):
            cleared.text(x, y+2., f"{rate['clears']}/{rate['denominator']}", ha="center", color=colors[i], fontsize=9)
    phase.set(xticks=np.arange(5), xticklabels=(*labels, "Practice clear"), ylim=(0, 9.8), ylabel="Original practice runs",
              title="Verified phases reached and true practice clears")
    cleared.set(xticks=np.arange(len(stocks)), xticklabels=[s.replace("letty-", "").replace("-", "/") for s in stocks],
                ylim=(0, 108), ylabel="Verified clear rate (%)", xlabel="Starting spares / Bombs", title="Observed outcomes by assigned stock")
    phase.legend(frameon=False, loc="upper right", fontsize=8)
    for ax in (phase, cleared):
        ax.grid(axis="y", color="#E1E8EE", linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    complete, strict = len(pooled["complete_pairs"]), len(report["strict_timing_sensitivity"]["complete_pairs"])
    phase_pairs = len(pooled["candidate_minus_parent"]["ordinal"]["paired_seeds"])
    da = pooled["candidate_minus_parent"]["practice_clear"]
    point = da["mean"]
    rate = f"Paired practice-clear difference {100*point:+.1f} pp. " if point is not None else ""
    fig.suptitle("TH07 Normal · Full Letty practice holdout", x=.078, ha="left", fontsize=16, fontweight="bold")
    fig.text(.085, .023, rate+f"{complete} outcome pairs, {phase_pairs} with full phase evidence, {strict} fixed-window pairs.",
             fontsize=9, color="#4B5963")
    fig.subplots_adjust(left=.093, right=.985, top=.83, bottom=.20, wspace=.32)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("result", "output"):
        parser.add_argument(name, type=Path)
    plot(**vars(parser.parse_args()))
