"""Plot replay-fit loss and own-history calibration for TH07 movement."""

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
    arms = ("parent", "scalar", "asymmetric")
    names = ("Parent", "Scalar hold", "Asymmetric dwell")
    colors = ("#73849a", "#258087", "#264d7e")
    txt = "#182940"
    figure, axes = plt.subplots(1, 3, figsize=(14, 5.3), gridspec_kw={"width_ratios": [.86, 1.08, 1.08]})
    figure.patch.set_facecolor("#f8fafc")
    figure.suptitle("TH07 learned movement dwell on eight human replay authors", x=.06, ha="left",
                    color=txt, fontsize=18, weight="bold")
    figure.text(.06, .88, "Author-held-out validation using the same original decisions for all three models",
                fontsize=11, color="#4a6079")
    means = data["macro"]["whole_stage1"]["condition"]
    nll = [means[key]["teacher_nll"] for key in arms]
    axes[0].barh(np.arange(3),nll,color=colors,height=.57)
    axes[0].set_yticks(np.arange(3),names)
    axes[0].invert_yaxis()
    axes[0].set_title("Teacher-forced movement NLL",loc="left",fontsize=11,pad=12)
    axes[0].set_xlim(0,max(nll)*1.18)
    for i,value in enumerate(nll):
        axes[0].text(value+.03,i,f"{value:.3f}",va="center",color=txt,fontsize=10)

    early = data["macro"]["before_tick2000"]["condition"]
    late = data["macro"]["first_384_from_confirmed_letty"]["condition"]
    x = np.arange(2)
    for ax,key,title in zip(axes[1:],("switch","neutral"),("Direction switch","Neutral occupancy"),strict=True):
        for i,(arm,name,color) in enumerate(zip(arms,names,colors,strict=True)):
            values = [region[arm]["own_history_"+key]*100 for region in (early,late)]
            ax.bar(x+(i-1)*.24,values,width=.19,color=color,label=name)
        targets = [region["parent"]["actual_"+key]*100 for region in (early,late)]
        ax.scatter(x,targets,marker="D",s=39,facecolor="#e06b45",edgecolor="white",linewidth=.8,
                   zorder=4,label="Actual human")
        ax.set_title(title+" in free history",loc="left",fontsize=11,pad=12)
        ax.set_xticks(x,["Opening","Visible Letty"])
        ax.set_ylabel("Decision share (%)")
        ax.set_ylim(0,100)
    for axis in axes:
        axis.grid(axis="x" if axis is axes[0] else "y",alpha=.18)
        axis.set_axisbelow(True)
        axis.tick_params(length=0,labelcolor=txt)
        axis.set_facecolor("#f8fafc")
        for spine in axis.spines.values():
            spine.set_visible(False)
    handles, labels = axes[2].get_legend_handles_labels()
    figure.legend(handles,labels,ncol=4,loc="lower center",bbox_to_anchor=(.56,.04),frameon=False)
    figure.tight_layout(rect=(.06,.15,.97,.84),w_pad=2.6)
    figure.savefig(args.figure,dpi=160,bbox_inches="tight")


if __name__ == "__main__":
    main()
