"""Plot camera coverage and exact frozen-policy differences across six originals."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(report, image):
    with report.open(encoding="utf-8") as stream:
        data = json.load(stream)
    rows = sorted(data["originals"], key=lambda row:(row["arm_tick"],row["host"]))
    x = np.arange(len(rows))
    labels = [f"{row['arm_tick']}\n{row['host'].title()}" for row in rows]
    observed = np.array([row["compared_gray"] for row in rows])
    changed = np.array([row["different_gray"] for row in rows])
    equal = observed-changed
    fig, (a,b) = plt.subplots(1,2,figsize=(12,4.3),constrained_layout=True)
    a.bar(x,equal,color="#377992",label="Equal")
    a.bar(x,changed,bottom=equal,color="#ca753d",label="Different")
    a.bar(x,30-observed,bottom=observed,color="#d0d3d3",label="Unavailable")
    a.set(ylabel="Registered windows",title="A. Original camera availability and disagreement")
    a.legend(frameon=False,fontsize=9)
    for i,row in enumerate(rows):
        count = row["temporal_known"]
        if count > 0:
            mean = row["sum_joint_tv"]/count*100
            b.bar(i,mean,color="#377992")
            b.text(i,mean+.12,f"n={count}",ha="center",fontsize=9)
        else:
            b.text(i,.15,"No pair",ha="center",fontsize=9,color="#50595e")
    b.axhline(3,color="#a05d37",linestyle="--",linewidth=1,label="3% point threshold")
    ceiling = max(6.5, max((100*row["sum_joint_tv"]/row["temporal_known"]
                            for row in rows if row["temporal_known"]),default=0)+1)
    b.set(ylabel="Mean joint-action total variation (%)",title="B. Paired inputs on the frozen parent",ylim=(0,ceiling))
    b.legend(frameon=False,fontsize=9)
    for panel in (a,b):
        panel.set(xlabel="Native clock at arming and host",xticks=x,xticklabels=labels)
        panel.tick_params(axis="x",labelsize=8)
        panel.grid(axis="y",alpha=.18)
        panel.set_axisbelow(True)
        panel.spines[["top","right"]].set_visible(False)
    fig.savefig(image,dpi=175)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report",type=Path)
    cli.add_argument("image",type=Path)
    plot(**vars(cli.parse_args()))
