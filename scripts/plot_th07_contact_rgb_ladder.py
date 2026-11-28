"""Summarize the exact matched-crop contact detector comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "low_gray4":"Low gray, 4t",
    "low_gray1":"Low gray, 1t",
    "native_gray4":"Native gray, 4t",
    "native_gray1":"Native gray, 1t",
    "native_rgb4":"Native RGB, 4t",
    "native_rgb1":"Native RGB, 1t",
}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report",type=Path)
    cli.add_argument("figure",type=Path)
    args=cli.parse_args()
    data=json.loads(args.report.read_bytes())
    report=data["learned_frame_views"]
    y=np.arange(len(LABELS))
    methods=[report[k]["summary"] for k in LABELS]
    colors=["#8398ad","#8398ad","#4a8097","#4a8097","#467c73","#467c73"]
    text="#1c3043"
    fig,axs=plt.subplots(1,3,figsize=(14.0,6.0),sharey=True)
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle("TH07 visual contact detection across six matched camera views",x=.065,ha="left",
                 color=text,fontsize=18,weight="bold")
    fig.text(.065,.886,"Three original TRAIN sources, nine contacts, and the same 208 native decisions for every view.",
             fontsize=10.5,color="#526a80")
    auc=axs[0]
    for i,(m,c) in enumerate(zip(methods,colors,strict=True)):
        q=m["ranks"]["auc"]
        lo,hi=q["descriptive_credit_bootstrap_95"]
        point=q["author_macro"]
        auc.errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt="o",color=c,capsize=3,markersize=6)
    auc.axvline(.5,color="#8292a1",lw=1,ls="--")
    auc.set_xlim(0,1)
    auc.set_title("Held-credit AUROC",loc="left",fontsize=11,pad=13)
    auc.set_xlabel("Equal credit weight")

    event=axs[1]
    hit=[m["early_detection"]["10"]["detected"] for m in methods]
    early=[m["early_detection"]["8"]["detected"] for m in methods]
    event.barh(y,hit,height=.55,color=colors)
    event.scatter(early,y,s=25,facecolor="white",edgecolor=colors,zorder=3)
    for i,n in enumerate(hit):
        event.text(n+.25,i,f"{n}/9",va="center",color=text,fontsize=9)
    event.set_ylim(len(y)-.6,-.6)
    event.set_xlim(-.17,10.1)
    event.set_xticks([0,3,6,9])
    event.set_title("Contacts detected by +10 ticks",loc="left",fontsize=11,pad=13)
    event.set_xlabel("Open circle marks +8 ticks")

    false=axs[2]
    points=[100*m["all_sampled_decisions"]["point_request_probability"] for m in methods]
    for i,(m,c) in enumerate(zip(methods,colors,strict=True)):
        lo,hi=m["all_sampled_decisions"]["descriptive_credit_bootstrap_95"]
        x=points[i]
        false.errorbar(x,i,xerr=[[x-100*lo],[100*hi-x]],fmt="o",color=c,capsize=3,markersize=6)
    false.axvline(.4,color="#b06248",lw=1.4,ls="--")
    false.set_title("False requests in sampled windows",loc="left",fontsize=11,pad=13)
    false.set_xlabel("Share of sampled decisions (%)")
    auc.set_yticks(y, list(LABELS.values()))
    for axis in axs:
        axis.set_facecolor("#f8fafc")
        axis.tick_params(length=0,colors="#435b71")
        axis.grid(axis="x",alpha=.18)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.text(.065,.045,"Whiskers describe whole-credit resampling. The windows enrich contacts and do not estimate a population false rate.",
             fontsize=9,color="#526a80")
    fig.tight_layout(rect=(.065,.11,.98,.85),w_pad=2.4)
    fig.savefig(args.figure,dpi=160,bbox_inches="tight")


if __name__=="__main__":
    main()
