"""Show measured outcomes of all nine choices at a verified native intervention."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def run(study, output):
    receipt = json.loads((study / "independent-result.json").read_bytes())
    origin = json.loads((study / "selected.json").read_bytes())
    pivot = receipt["lookback_intervention"]
    camera = np.fromfile(study / "source/original-gray-hud.bin", dtype=np.uint8).reshape(-1, 13824)
    original = camera[pivot["index"]-origin["index"], :112*96].reshape(112, 96)
    directions = [receipt["arms"][f"d{i}"] for i in range(9)]
    groups = [0 if d["native_miss_within_horizon"] else 1 if d["native_miss_within_followup"] else 2 for d in directions]
    fig, (playfield, grid) = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    playfield.imshow(original, cmap="gray", interpolation="nearest")
    playfield.set_title(f"Original playfield · tick {pivot['tick']}")
    playfield.set_axis_off()
    grid.imshow(np.array(groups).reshape(3, 3), cmap=ListedColormap(["#e9b7ad", "#ead389", "#9fc8b4"]), vmin=-.5, vmax=2.5)
    names = ("Up-left", "Up", "Up-right", "Left", "Neutral", "Right", "Down-left", "Down", "Down-right")
    for i, d in enumerate(directions):
        ticks = d["alive_until_tick"]
        result = f"Miss at +{ticks}t" if d["native_miss_within_followup"] else f"Alive through +{ticks}t"
        grid.text(i % 3, i // 3, f"{names[i]}\n{result}", ha="center", va="center", fontsize=10)
    grid.set_title("8-tick movement intervention, then frozen parent")
    grid.set(xticks=[], yticks=[])
    fig.suptitle("TH07 Normal · Lingering Cold · one zero-stock TRAIN state", fontsize=13)
    fig.savefig(output, dpi=168)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("output", type=Path)
    run(**vars(cli.parse_args()))
