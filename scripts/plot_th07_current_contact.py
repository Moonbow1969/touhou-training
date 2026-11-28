"""Plot witnessed event recall and per-decision false requests separately."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary",type=Path)
    parser.add_argument("corrected",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    report = json.loads(args.primary.read_bytes())["models"]
    corrected = json.loads(args.corrected.read_bytes())["models"]
    keys = ("frozen_features","local_temporal_conv")
    names = ("Frozen visual features","Local temporal convolution")
    colors = ("#32678b","#628983")
    labels = ("Six calibration-study\ncredit-out originals","631/632\nfrozen transfer","Six corrected\nfrozen transfer")
    panels = {arm: [report[arm]["primary_summary"],report[arm]["transfer_summary"],corrected[arm]["summary"]]
              for arm in keys}
    fig,(events,false) = plt.subplots(1,2,figsize=(12.7,5.8))
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle("TH07 current-contact detection at a low false-request budget",x=.07,ha="left",
                 color="#1d3044",fontsize=17,weight="bold")
    fig.text(.07,.885,"Exact original camera pairs. All sides use the captured frame and its four-tick predecessor.",
             color="#50647a",fontsize=10.5)
    x=np.arange(3)
    for arm,color,name,shift in zip(keys,colors,names,(-.18,.18),strict=True):
        rows=panels[arm]
        n=np.array([r["physically_certified_contact_events"] for r in rows])
        event8=np.array([r["detected_by_8"] for r in rows])
        event11=np.array([r["detected_by_11"] for r in rows])
        events.bar(x+shift,event11/n*100,width=.27,color=color,label=name)
        events.scatter(x+shift,event8/n*100,facecolors="white",edgecolors=color,zorder=5,s=26)
        for i,(a,b) in enumerate(zip(event11,n,strict=True)):
            events.text(x[i]+shift,a/b*100+1.6,f"{a}/{b}",ha="center",fontsize=9,color=color)
        measured=np.array([r["false_probability_per_verified_decision"]*100 for r in rows])
        upper=np.array([r["descriptive_credit_bootstrap_95_upper"]*100 for r in rows])
        false.bar(x+shift,measured,width=.27,color=color)
        false.errorbar(x+shift,measured,yerr=np.stack((np.zeros_like(upper),np.maximum(0,upper-measured))),
                       fmt="none",ecolor=color,capsize=3,linewidth=1)
    events.set_title("Contact events detected within 11 native ticks",loc="left",fontsize=11,pad=14)
    events.set_ylabel("Detected contact events (%)")
    max_event=max(r["detected_by_11"]/r["physically_certified_contact_events"] for rs in panels.values() for r in rs)*100
    events.set_ylim(0,max(12,max_event+6))
    false.axhline(.40,color="#a65942",ls="--",lw=1.3)
    false.text(.98,.40,"  target 0.40%",color="#a65942",fontsize=9,ha="right",va="bottom",
               transform=false.get_yaxis_transform())
    false.set_title("False requests per verified decision",loc="left",fontsize=11,pad=14)
    false.set_ylabel("False-request rate (%)")
    for ax in (events,false):
        ax.set_xticks(x,labels)
        ax.tick_params(length=0,colors="#344b62")
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
        ax.set_facecolor("#f8fafc")
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles,legend=events.get_legend_handles_labels()
    fig.legend(handles,legend,loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.53,.07))
    fig.text(.07,.035,"Open circles mark the stricter 8-tick deadline. Whiskers show the descriptive one-sided credit bootstrap upper.",
             color="#50647a",fontsize=9)
    fig.tight_layout(rect=(.065,.16,.97,.84),w_pad=3)
    fig.savefig(args.output,dpi=160,bbox_inches="tight")


if __name__=="__main__":
    main()
