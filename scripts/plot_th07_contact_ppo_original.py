"""Plot qualification-aware paired TH07 Normal outcomes."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(result, output):
    scored = json.loads(result.read_bytes())
    rows = scored["exact_pairs"]["paired_results"]
    arms = ("parent", "contact")
    labels = ("Frozen parent", "Protected PPO")
    shades = ("#246184", "#A45A33")
    fig, (clock, casts) = plt.subplots(1, 2, figsize=(10.0, 4.3))
    for ax, key, title in (
        (clock, "stage1_native_ticks", "Last original Stage 1 tick"),
        (casts, "native_bomb_units_spent", "Actual Bombs consumed"),
    ):
        for i, row in enumerate(rows):
            vals = [row["arms"][arm][key] for arm in arms]
            ax.plot(vals, [i, i], color="#BAC3CB", zorder=2)
            for k, (v, color, name) in enumerate(zip(vals, shades, labels, strict=True)):
                ax.scatter(v, i + (-.08 if k == 0 else .08), label=name if i == 0 else None, color=color,
                           s=44, edgecolor="white", linewidth=.5, zorder=3, marker="o" if k == 0 else "s")
        ax.set_xlabel(title)
        ax.set_yticks(range(len(rows)), [str(e["seed"]) for e in rows])
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#E2E8EB", zorder=0)
        ax.set_axisbelow(True)
    clock.set_ylabel("Original controller seed")
    handles, names = clock.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower left", ncols=2, frameon=False, bbox_to_anchor=(.10, -.01))
    fig.suptitle("TH07 Normal · Full original Game Start", x=.11, ha="left", fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=.12, right=.98, top=.83, bottom=.20, wspace=.29)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("result", type=Path)
    cli.add_argument("output", type=Path)
    plot(**vars(cli.parse_args()))
