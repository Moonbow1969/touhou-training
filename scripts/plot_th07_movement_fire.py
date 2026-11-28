"""Render native action diagnostics and offline movement-fold results for TH07."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.audit_th07_normal_letty_reach import load


def plot(audit, dwell, fit, figure_path):
    phase = "name_entry_first_384_ticks"
    a = load(audit)
    d = load(dwell)
    f = load(fit)
    human = a["human_native_phase_counts"][phase]
    parent = a["policy_native_phase_counts"][phase]
    colors = ("#2A6A5C", "#A85240")
    fig, (actions, offline) = plt.subplots(1, 2, figsize=(11.8, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    group = np.arange(4)
    for i, (row, movement, label) in enumerate(zip((human, parent), (d["human_native_dwell"], d["parent_native_dwell"]),
                                                   ("Four human replays", "Five parent credits"), strict=True)):
        values = [row["native_word_rate"][k] for k in ("shooting", "movement")]
        values += [row["direction_change_rate_per_adjacent_tick"],
                   movement["moving"]["run_shares_of_one_decision_or_less"]]
        x = group + (i - .5) * .29
        actions.bar(x, np.asarray(values) * 100, color=colors[i], label=label, width=.28)
        for xx, yy in zip(x, values, strict=True):
            actions.text(xx, yy * 100 + 2, f"{yy:.0%}", color=colors[i], ha="center", fontsize=9)
    actions.set(ylim=(0, 120), ylabel="Percent", xticks=group,
                xticklabels=("Shoot held", "Moving", "Direction changed", "Moves ≤4 ticks"),
                title="Original input after Letty name appears")
    actions.legend(loc="upper center", frameon=False, ncols=2, fontsize=9)
    samples = sorted(f["leave_one_train_author_out"].items())
    names = {str(row["source_id"]): row["author"] for row in a["human_rows"]}
    x = np.arange(len(samples))
    for i, (key, label) in enumerate((("late_before_name", "Before Letty entry"),
                                      ("first_1000_ticks_after_name", "After Letty entry"))):
        delta = [row[key]["fitted"]["movement_nll"] - row[key]["frozen"]["movement_nll"] for _, row in samples]
        offline.bar(x + (i - .5) * .29, delta, width=.28, color=colors[i], label=label)
    offline.axhline(0, color="#61717D", linewidth=.8)
    offline.set(xticks=x, xticklabels=[names[author] for author, _ in samples],
                ylabel="Change in movement NLL (lower is better)", title="Leave-one-training-author-out checks")
    offline.legend(loc="lower right", frameon=False, fontsize=9)
    for axes in (actions, offline):
        axes.spines[["right", "top"]].set_visible(False)
        axes.grid(axis="y", color="#DDE6EB", zorder=0, linewidth=.6)
        axes.set_axisbelow(True)
        axes.tick_params(axis="x", rotation=10)
    fig.suptitle("TH07 Normal · Stage 1 movement and fire", x=.068, ha="left", fontsize=16, weight="bold")
    fig.text(.068, .02, "First 384 native ticks after the original name witness, truncated at the real endpoint. "
             "All shown captures and author folds are TRAIN.", fontsize=9, color="#4B555F")
    fig.subplots_adjust(left=.10, right=.978, top=.84, bottom=.19, wspace=.31)
    fig.savefig(figure_path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "dwell", "fit", "figure_path"):
        cli.add_argument(name, type=Path)
    plot(**vars(cli.parse_args()))
