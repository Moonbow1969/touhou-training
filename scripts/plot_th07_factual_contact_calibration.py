"""Plot the frozen original-credit contact calibration and alert diagnostics."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS=("B1","B2","B3","B3_native","M2","M4")
LABELS=("Intercept","Clock","Clock + RGB pose","Clock + native pose","Two frames","Four frames")
COLORS=("#086972","#7043ab")


def plot(fit,output):
    report=json.loads((fit/"report.json").read_bytes())
    audit=json.loads((fit/"source-audit.json").read_bytes())
    aggregate=report["aggregate"]
    fig,axes=plt.subplots(2,2,figsize=(13.2,8.4),layout="constrained")
    ap,detection,reliability,lead=axes.ravel()
    x=np.arange(len(METHODS))
    for index,horizon in enumerate(("32","64")):
        scope=aggregate[horizon]
        meters=[scope["credit_macro"][key]["auprc"] for key in METHODS]
        alerts=[scope["retrospective_alerts"][key]["event_recall"] for key in METHODS]
        position=x+(index-.5)*.35
        ap.bar(position,meters,.33,color=COLORS[index],label=f"H{horizon}")
        detection.bar(position,alerts,.33,color=COLORS[index],label=f"H{horizon}")
    ap.set_title("Whole-original macro average precision")
    ap.set_ylabel("AUPRC")
    for ax in (ap,detection):
        ax.set_xticks(x,LABELS,rotation=24,ha="right")
        ax.legend(frameon=False)
    detection.set_title("Alerted original contacts at ≤2% held negative FPR")
    detection.set_ylabel("Independent contact recall")
    detection.axhline(.5,ls="--",lw=1,color="#647080")
    detection.set_ylim(0,1)

    with np.load(fit/"out-of-original-predictions.npz",allow_pickle=False) as held:
        seeds=[row["held_original"] for row in report["folds"]]
        labels=np.concatenate([held[f"{seed}_labels"][:,0] for seed in seeds])
        known=labels>=0
        bins=np.array([0,.01,.025,.05,.1,.2,.4,.65,1])
        for color,method,name in zip(COLORS,("B3","M4"),("Clock + RGB pose","Four frames"),strict=True):
            pred=np.concatenate([held[f"{seed}_{method}"][:,0] for seed in seeds])
            groups=np.digitize(pred,bins[1:-1])
            px,py=[],[]
            for i in range(len(bins)-1):
                selected=(groups==i)&known
                if selected.any():
                    px.append(float(pred[selected].mean()))
                    py.append(float(labels[selected].mean()))
            reliability.plot(px,py,"o-",color=color,label=name,markersize=4)
        limits=reliability.get_xlim()
        top=max(limits[1],reliability.get_ylim()[1])
        reliability.plot([0,top],[0,top],ls="--",color="#647080",lw=1)
        reliability.set_xlim(0,top)
        reliability.set_ylim(0,top)
    reliability.set_title("H32 reliability on all known held decisions")
    reliability.set_xlabel("Mean predicted contact probability")
    reliability.set_ylabel("Observed contact frequency")
    reliability.legend(frameon=False)

    for i,horizon in enumerate(("32","64")):
        for j,method in enumerate(("B3","M4")):
            values=sorted(aggregate[horizon]["retrospective_alerts"][method]["earliest_alert_lead_native_ticks"])
            label=f"H{horizon} · {LABELS[METHODS.index(method)]} ({len(values)})"
            if values:
                lead.ecdf(values,complementary=True,color=COLORS[i],linestyle="-" if j else "--",label=label)
            else:
                lead.plot([],[],color=COLORS[i],linestyle="-" if j else "--",label=label)
    lead.set_xlabel("Native ticks before contact")
    lead.set_ylabel("Share of alerted contacts")
    lead.set_title("First alert lead among detected contacts")
    lead.set_xlim(8,65)
    lead.legend(frameon=False,fontsize=8)
    for ax in axes.ravel():
        ax.grid(axis="y",alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"TH07 Normal factual contact calibration · {len(audit['originals'])} independent original credits",fontsize=14,weight="bold")
    fig.savefig(output,dpi=170)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(args.fit,args.output)
