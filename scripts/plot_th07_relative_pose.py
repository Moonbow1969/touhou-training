"""Draw the held native localization comparison and pose learning curves."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(report, out):
    result = json.loads(report.read_bytes())
    figure, (metrics, loss) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    n = np.arange(2)
    for mode, color, label, offset in (("gray", "#6B7785", "Grayscale", -.16), ("rgb", "#297881", "RGB", .16)):
        info = result["modes"][mode]
        titles = [f"Credit {row['credit']}\n{row['metrics']['rows']:,} native windows" for row in info["held"]]
        values = [row["metrics"]["radial_rmse_px"] for row in info["held"]]
        bars = metrics.bar(n+offset, values, width=.30, color=color, label=label)
        metrics.bar_label(bars, fmt="%.1f", padding=3)
        loss.plot([r["update"] for r in info["curve"]], [r["total"] for r in info["curve"]],
                  color=color, label=label, marker="o", markersize=3)
    metrics.set(title="Original credits held out by run", xticks=n, xticklabels=titles,
                ylabel="Position RMSE in native pixels ↓", ylim=(0, 104))
    loss.set(title="Exact native position supervision", xlabel="Optimizer update", ylabel="Training pose objective ↓")
    for panel in (metrics, loss):
        panel.grid(axis="y", alpha=.25)
        panel.set_axisbelow(True)
        panel.spines[["top", "right"]].set_visible(False)
        panel.legend(frameon=False)
    figure.savefig(out, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    plot(options.report, options.output)
