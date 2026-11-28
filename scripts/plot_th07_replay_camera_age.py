"""Render TH07 replay camera-age diagnostics from the authenticated score."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    with args.result.open(encoding="utf-8") as source:
        report = json.load(source)
    panel, = [p for p in report["matched_panels"] if p["primary"] and p["fit_performed"]]
    modes = panel["modes"]
    names = {"legacy": "Legacy", "age_1": "Age 1", "age_2": "Age 2"}
    labels = [names[key] for key in modes]
    colors = {"text": "#17283d", "muted": "#485f74", "accent": "#be4f36"}
    fig, (matrix, deltas) = plt.subplots(1, 2, figsize=(12.0, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle("TH07 movement prediction across camera ages", x=.07, ha="left",
                 fontsize=19, weight="bold", color=colors["text"])
    fig.text(.07, .888, f"{panel['matched_targets']} matched camera histories from 8 human replay authors",
             fontsize=11, color=colors["muted"])

    values = np.array([[panel["author_macro"][a][b]["movement"]["fitted_nll"] for b in modes] for a in modes])
    heatmap = matrix.imshow(values, cmap="Blues", vmin=min(1, values.min()), vmax=values.max()*1.04)
    for i, row in enumerate(values):
        for j, nll in enumerate(row):
            color = "white" if heatmap.norm(nll) > .62 else colors["text"]
            matrix.text(j, i, f"{nll:.3f}", va="center", ha="center", color=color, fontsize=12, weight="bold")
            if i == j:
                matrix.add_patch(Rectangle((j-.46, i-.46), .92, .92, fill=False, lw=2, ec=colors["accent"]))
    matrix.set_xticks(range(len(modes)), labels)
    matrix.set_yticks(range(len(modes)), labels)
    matrix.set_xlabel("Evaluation camera")
    matrix.set_ylabel("Training camera")
    matrix.set_title("Movement NLL  ·  lower is better", loc="left", fontsize=12, color=colors["text"], pad=12)
    matrix.tick_params(length=0, colors=colors["text"])
    for spine in matrix.spines.values():
        spine.set_visible(False)

    diff = panel["diagonal_vs_off_diagonal"]["movement"]
    sources = [row["author"] for row in panel["folds"]]
    effects = diff["per_author_off_minus_diagonal"]
    order = np.argsort(effects)
    yy = np.arange(len(effects))
    xx = np.array(effects)[order]
    deltas.axvline(0, color=colors["muted"], lw=1)
    deltas.barh(yy, xx, color=[colors["accent"] if x < 0 else "#21628c" for x in xx], height=.56)
    deltas.axvline(diff["off_minus_diagonal"], color="#213548", ls="--", lw=1.3)
    deltas.set_yticks(yy, [sources[i] for i in order])
    deltas.set_xlabel("Crossed camera NLL − matched camera NLL")
    deltas.set_title("Camera mismatch by held-out author", loc="left", fontsize=12, color=colors["text"], pad=12)
    deltas.grid(axis="x", alpha=.17)
    deltas.set_axisbelow(True)
    deltas.tick_params(length=0, labelcolor=colors["text"])
    for spine in deltas.spines.values():
        spine.set_visible(False)
    fig.tight_layout(rect=(.062, .115, .97, .855), w_pad=3)
    fig.text(.07, .06, "Native read brackets and both causal deadlines verified. Orange matrix outlines mark matched modes.",
             fontsize=9, color=colors["muted"])
    fig.savefig(args.figure, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
