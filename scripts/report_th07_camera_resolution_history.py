"""Report author-paired effects from the original TH07 resolution and history factorial."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.fit_th07_camera_resolution_history import SPECS
from scripts.fit_th07_movement_persistence import dump
from scripts.th07_retail_fragment_intake import sha


def arm(width, states):
    return f"{width}-pixels-{states}-states"


def run(source, directory):
    report = json.loads(source.read_bytes())
    outcomes = report["train_author_folds"]
    groups = tuple(sorted(outcomes[arm(*SPECS[0])]))
    scores = ("switch_direction_nll", "switch_direction_balanced_accuracy")
    measures = {name: np.array([[outcomes[arm(*setting)][group]["scores"][name] for group in groups] for setting in SPECS])
                for name in scores}
    rng = np.random.default_rng(21752200)
    replicates = rng.integers(len(groups), size=(10000,len(groups)))
    comparisons = {}
    for label, pairs in (("resolution_1_state", (0, 1)), ("resolution_4_states", (2, 3)),
                         ("history_96_pixels", (0, 2)), ("history_192_pixels", (1, 3))):
        a, b = pairs
        before, after = measures[scores[0]][[a,b]]
        acc_a, acc_b = measures[scores[1]][[a,b]]
        nll = (after-before) / before
        accuracy = 100 * (acc_b - acc_a)
        comparisons[label] = dict(nll_relative_mean=float(nll.mean()), nll_relative_ci=np.quantile(nll[replicates].mean(1),[.025,.975]).tolist(),
                                  balanced_accuracy_points=float(accuracy.mean()),
                                  balanced_accuracy_points_ci=np.quantile(accuracy[replicates].mean(1),[.025,.975]).tolist(),
                                  authors_at_joint_threshold=int(((nll<=-.05)&(accuracy>=2)).sum()))
    directory.mkdir(parents=True, exist_ok=True)
    dump(directory / "factorial-summary.json", dict(source_sha256=sha(source), authors=len(groups), wall_seconds=report["wall_seconds"],
         mean_by_arm={arm(*setting):{name: float(measures[name][i].mean()) for name in scores} for i,setting in enumerate(SPECS)},
         comparisons=comparisons))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    labels = ("96×112\n1 state", "192×224\n1 state", "96×112\n4 states", "192×224\n4 states")
    for idx, (axis,name) in enumerate(zip(axes,scores,strict=True)):
        values = measures[name] * (100 if idx else 1)
        axis.plot(np.arange(4), values, color="#73819e", alpha=.35, lw=1, marker=".", ms=5)
        axis.plot(np.arange(4), values.mean(1), color="#004873", lw=3, marker="o", ms=7, label="Author mean")
        axis.set_xticks(np.arange(4), labels)
        axis.set_ylabel("Balanced direction accuracy (%)" if idx else "Direction negative log-likelihood")
        axis.set_title("Which direction on real switching frames")
        axis.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, loc="best")
    figure.suptitle(f"TH07 Normal Reimu A · {len(groups)} original TRAIN authors held out in turn")
    figure.savefig(directory / "factorial-author-effects.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run(args.source, args.directory)
