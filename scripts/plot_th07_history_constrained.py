"""Show whether learned TH07 histories meet frozen movement calibration bounds."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    data = json.loads(args.result.read_bytes())
    report = data["author_macro_gates"]
    phases = ("whole_stage1", "before_tick2000", "first_384_from_confirmed_letty")
    phase_labels = ["Stage 1", "Opening", "Visible Letty"]
    arms = ("scalar_start", "scalar_constrained", "asymmetric_start", "asymmetric_constrained")
    names = ("Scalar teacher fit", "Scalar + rollout loss", "Asymmetric teacher fit", "Asymmetric + rollout loss")
    colors = ("#8b9cb0", "#536e8b", "#4b9b99", "#207870")
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 5.7))
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle("TH07 movement calibration under learned action history", x=.06, ha="left",
                 fontsize=18, color="#172940", weight="bold")
    fig.text(.06,.887,"Exact 48-decision original clips. Each author is excluded from its own fitting fold.",
             fontsize=10.5,color="#4c6178")
    y = np.arange(3)
    panels = (("switch_bias", "Direction switch bias", [-3,3]),
              ("neutral_bias", "Neutral occupancy bias", [-3,3]),
              ("neutral_survival", "Long neutral run probability", [0,10]))
    for ax,(metric,title,zone) in zip(axes,panels,strict=True):
        ax.axvspan(*zone,color="#d5e8e6",alpha=.9,zorder=0)
        for i,(arm,name,color) in enumerate(zip(arms,names,colors,strict=True)):
            values = [report[k]["arms"][arm][metric] for k in phases]
            values = [v*100 if v is not None else np.nan for v in values]
            ax.scatter(values,y+(i-1.5)*.15,c=color,s=56,label=name,zorder=4,edgecolors="white",linewidth=.6)
        ax.set_yticks(y,phase_labels)
        ax.invert_yaxis()
        ax.set_title(title,loc="left",color="#172940",fontsize=12,pad=13)
        ax.set_xlabel("Probability (%)" if metric=="neutral_survival" else "Difference from original (pp)")
        ax.set_facecolor("#f8fafc")
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,labelcolor="#324b65")
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.53,.055))
    fig.text(.06,.036,"Shaded areas show the predeclared tolerances. Bias is predicted minus original.",
             fontsize=9,color="#4c6178")
    fig.tight_layout(rect=(.06,.16,.98,.85),w_pad=2.2)
    fig.savefig(args.figure,dpi=160,bbox_inches="tight")


if __name__ == "__main__":
    main()
