"""Plot physically verified TH07 localization and control prediction errors."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCOPES=("all","late_4000","first_384_from_verified_letty")
NAMES=("All Stage 1","Tick 4,000+","Letty +384t")
DYNAMICS={
    "zero": "Zero motion",
    "carried_native_past_motion": "Prior native motion",
    "empirical_consumed_action_only": "Consumed action only",
    "frozen_visual_only": "Frozen vision",
    "frozen_visual_action": "Frozen vision + action",
    "spatial_visual_only": "Spatial vision",
    "spatial_visual_action": "Spatial vision + action",
    "spatial_permuted_action": "Spatial vision + shuffled action",
}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report",type=Path)
    cli.add_argument("figure",type=Path)
    args=cli.parse_args()
    report=json.loads(args.report.read_bytes())["equal_original_summary"]
    fig,(a,b)=plt.subplots(1,2,figsize=(13.2,6.0),gridspec_kw={"width_ratios":[.98,1.15]})
    fig.patch.set_facecolor("#f8fafc")
    txt="#172c42"
    fig.suptitle("TH07 camera localization and four-tick control prediction",x=.065,ha="left",
                 color=txt,fontsize=18,weight="bold")
    count=report["all"]["unique_decisions"]
    fig.text(.065,.888,f"{count:,} exact normal-state decisions from 14 held-out original TRAIN credits",
             fontsize=11,color="#526b83")
    x=np.arange(len(SCOPES))
    for arm,shift,name,c in (("frozen",-.12,"Frozen visual latent","#8297af"),("spatial",.12,"Spatial heatmap","#266c82")):
        values=[report[s]["results"]["position"][arm]["radial_rmse"] for s in SCOPES]
        pos=np.array([y["equal_credit_mean"] for y in values])
        ci=np.array([y["descriptive_credit_bootstrap_95"] for y in values])
        a.bar(x+shift,pos,width=.2,color=c,label=name)
        a.errorbar(x+shift,pos,yerr=np.stack((pos-ci[:,0],ci[:,1]-pos)),fmt="none",
                   ecolor=txt,capsize=3,linewidth=1)
    a.set_xticks(x,[f"{n}\n{report[s]['independent_originals']} credits" for s,n in zip(SCOPES,NAMES,strict=True)])
    a.set_ylabel("Current position radial RMSE (native px)")
    a.set_title("Camera localization",loc="left",fontsize=12,pad=12)
    a.legend(frameon=False,loc="best")

    controls=report["all"]["results"]["displacement"]
    ys=np.arange(len(DYNAMICS))
    vals=[controls[k]["radial_rmse"] for k in DYNAMICS]
    cross=np.asarray([r["equal_credit_mean"] for r in vals])
    ci=np.asarray([r["descriptive_credit_bootstrap_95"] for r in vals])
    palette=["#a3abb4","#a3abb4","#43526a","#8297af","#4e658c","#5c8a8b","#266c82","#ae7556"]
    b.barh(ys,cross,color=palette,height=.61)
    b.errorbar(cross,ys,xerr=np.stack((cross-ci[:,0],ci[:,1]-cross)),fmt="none",ecolor=txt,capsize=2,linewidth=1)
    b.set_yticks(ys,list(DYNAMICS.values()))
    b.invert_yaxis()
    b.set_xlabel("Future displacement radial RMSE (native px)")
    b.set_title("Four-tick motion prediction",loc="left",fontsize=12,pad=12)
    for axis in (a,b):
        axis.set_facecolor("#f8fafc")
        axis.tick_params(length=0,colors="#3e5a73")
        axis.grid(axis="y" if axis is a else "x",alpha=.18)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.text(.065,.052,"Whiskers describe resampling whole original credits. Shuffled inputs change only the supplied action.",
             fontsize=9,color="#526b83")
    fig.tight_layout(rect=(.065,.12,.99,.84),w_pad=2.7)
    fig.savefig(args.figure,dpi=160,bbox_inches="tight")


if __name__=="__main__":
    main()
