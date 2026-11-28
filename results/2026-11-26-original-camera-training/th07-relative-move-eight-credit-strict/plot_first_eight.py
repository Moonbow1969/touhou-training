"""Summarize the completed strict eight-credit model from saved held predictions."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = (("visual_relative","Relative RGB"),("phase_prior","Phase × direction"),
           ("clock_prior","Clock × direction"),("clock_pose_prior","Clock × visual pose"))
HORIZONS = ("64","160")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit",type=Path)
    cli.add_argument("destination",type=Path)
    args=cli.parse_args()
    report=json.loads((args.fit/"report.json").read_bytes())
    quality=json.loads((args.fit/"native-quality.json").read_bytes())
    assert quality["admission"]["credits"]==8 and report["policy_deployments"]==0
    assert report["admission"]["endeavor_outcome_mode"]=="strict-state"
    folds=report["folds"]
    assert len(folds)==len({row["held_credit"] for row in folds})==8
    draws=np.random.default_rng(21773001).integers(0,len(folds),size=(12000,len(folds)))
    values={}
    for key,label in METHODS:
        results={}
        for horizon in HORIZONS:
            cells=[fold[key]["supported_by_horizon"][horizon] for fold in folds]
            gain=np.asarray([row["gain_ticks"] for row in cells])
            base=[row["learned_minus_measured_free_ticks"] for row in cells
                  if row["learned_minus_measured_free_ticks"] is not None]
            results[horizon]=dict(held_macro_gain_from_same_intervention_parent=float(gain.mean()),
                                  credit_bootstrap_ci_95=np.quantile(gain[draws].mean(1),[.025,.975]).tolist(),
                                  held_macro_gain_from_measured_free_parent=float(np.mean(base)) if base else None,
                                  credits_with_measured_free=len(base))
        values[key]=results
    np.testing.assert_allclose(values["visual_relative"]["160"]["credit_bootstrap_ci_95"],
                               report["credit_macro"]["visual_gain_credit_bootstrap_95"],rtol=0,atol=1e-12)
    keys={row["credit_id"]:row for row in quality["rows"] if row["included_in_fit"]}
    fig,(left,right)=plt.subplots(1,2,figsize=(13,5.2),layout="constrained",gridspec_kw={"width_ratios":[1,1.22]})
    for i,(horizon,color) in enumerate(zip(HORIZONS,("#007c83","#3432a8"),strict=True)):
        observations=[values[key][horizon] for key,_ in METHODS]
        mids=np.asarray([r["held_macro_gain_from_same_intervention_parent"] for r in observations])
        bands=np.asarray([r["credit_bootstrap_ci_95"] for r in observations])
        left.errorbar(mids,np.arange(len(METHODS))+(i-.5)*.26,xerr=np.maximum(0,(np.stack((mids-bands[:,0],bands[:,1]-mids)))),
                      fmt="o",capsize=3,color=color,label=f"H{horizon}",markersize=5)
    left.axvline(0,color="#596579",lw=1)
    left.set_yticks(range(len(METHODS)),[label for _,label in METHODS])
    left.invert_yaxis()
    left.set_xlabel("Gain over parent under the same intervention (ticks)")
    left.set_title("Held-credit macro mean and 95% interval")
    left.legend(frameon=False,loc="best")
    y=np.arange(len(folds))
    shown=[]
    for index,fold in enumerate(folds):
        n=fold["held_credit"]
        row=keys[n]
        adaptive=row.get("anchor_selection")=="first-stable-in-window"
        point=fold["visual_relative"]["supported_by_horizon"]["160"]
        right.scatter(point["gain_ticks"],index,marker="o",color="#3432a8",zorder=3)
        observed=point["learned_minus_measured_free_ticks"]
        if observed is not None:
            right.scatter(observed,index,marker="D",facecolors="none",edgecolors="#d24b32",zorder=3)
        shown.append(f"{n} · t{row['anchor_tick']} · {'adaptive' if adaptive else 'fixed'}")
    right.axvline(0,color="#596579",lw=1)
    right.set_yticks(y,shown)
    right.invert_yaxis()
    right.set_xlabel("H160 survival gain (ticks)")
    right.set_title("Relative RGB on each original")
    right.scatter([],[],marker="o",color="#3432a8",label="Same forced intervention")
    right.scatter([],[],marker="D",facecolors="none",edgecolors="#d24b32",label="Measured free parent")
    right.legend(frameon=False,loc="best")
    for ax in (left,right):
        ax.grid(axis="x",alpha=.14)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("TH07 Normal · eight independent original credits · 16-tick movement",fontsize=14,weight="bold")
    args.destination.mkdir(exist_ok=True)
    fig.savefig(args.destination/"held-route-survival.png",dpi=180)
    doc=dict(whole_credit_n=8,output_horizons=[64,160],comparison_values=values,
             held_timing_strata=report["held_acquisition_strata"],
             official_eight_credit_gate=report["initial_eight_credit_point_gate"],
             strong_ranking=report["strong_ranking"],policy_deployments=0)
    (args.destination/"held-effect-summary.json").write_bytes((json.dumps(doc,indent=2)+"\n").encode())


if __name__=="__main__":main()
