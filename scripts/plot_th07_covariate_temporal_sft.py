"""Plot source-held imitation loss and the original camera capture comparison."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(path.read_bytes())


def plot(folder, output):
    report = load(folder / "report.json")
    folds = [load(folder / f"fold-{i + 1}.json") for i in range(report["fold_count"])]
    figure, (imitation, capture) = plt.subplots(1, 2, figsize=(10.8, 4.5), layout="constrained")
    authors = [fold["author"] for fold in folds]
    x = np.arange(len(folds))
    for key, name, color in (("uniform", "Uniform SFT", "#4A77B0"), ("weighted", "Weighted SFT", "#D16846")):
        nll = [fold["arms"][f"wide_{key}"]["scores"]["most_agent_quartile"]["joint"] for fold in folds]
        imitation.plot(x, nll, marker="o", linewidth=1.5, color=color, label=name)
    imitation.set(title="Movement + Focus on held authors", xticks=x, xticklabels=authors,
                  ylabel="Negative log likelihood ↓", xlabel="Highest agent-likeness quartile per held author")
    imitation.tick_params(axis="x", rotation=50, labelsize=8)
    imitation.legend(frameon=False)

    comparison = report["same_agent_trajectory_render_control"]
    for index, fold in enumerate(folds):
        by_mode = fold["same_agent_trajectory_render_control"]
        capture.plot([0, 1], [by_mode[mode]["auc"] for mode in ("live", "replay")], color="#97A8B9",
                     alpha=.62, marker="o", linewidth=1, label="Held author + agent source" if index == 0 else None)
    macro = comparison["held_source_macro_auc"]
    capture.plot([0, 1], [macro[mode] for mode in ("live", "replay")], color="#B14226", marker="D",
                 linewidth=2, label="Mean across folds")
    capture.set(title="Human vs. agent domain separation", xticks=[0, 1], xticklabels=["Live capture", "Replay capture"],
                ylim=(.47, 1.02), ylabel="Held-source AUROC",
                xlabel=f"Same trajectories and {comparison['shared_native_camera_rows']:,} shared native clocks")
    capture.axhline(.5, color="#737D89", alpha=.5, linewidth=1, linestyle="--")
    capture.legend(frameon=False)
    for axis in (imitation, capture):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#CCD4DE", alpha=.5)
        axis.set_axisbelow(True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.output)


if __name__ == "__main__":
    main()
