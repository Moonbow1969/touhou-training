"""Plot absolute measured and supported mixture comparisons from verified TH07 branches."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.th07_retail_fragment_intake import require, sha


def run(report_path,npz_path,predictions,output):
    report=json.loads(report_path.read_bytes())
    require(report["source_npz_sha256"]==sha(npz_path) and report["folds_archive_sha256"]==sha(predictions),
            "Frozen original outcomes or held estimates changed")
    labels=[]
    values=[]
    with np.load(npz_path,allow_pickle=False) as source, np.load(predictions,allow_pickle=False) as scores:
        for fold in report["folds"]:
            key=str(fold["held_credit"])
            actual=fold["visual_relative"]["supported_by_horizon"]["160"]
            index=scores[f"{key}_source_index"]
            physical=source["survival_ticks"][index,1:].astype(np.float64)
            logged=source["root_move_logits"][index].astype(np.float64)
            estimate=scores[f"{key}_estimate"].astype(np.float64)
            centered=estimate-estimate.mean(1,keepdims=True)
            correction=centered/np.maximum(np.sqrt((centered**2).mean(1,keepdims=True)),report["standardization_floor"])
            for logits,item in ((logged,"parent_same_intervention_value"),(logged+report["logit_mix_scale"]*correction,"candidate_value")):
                p=np.exp(logits-logits.max(1,keepdims=True))
                p/=p.sum(1,keepdims=True)
                reproduced=(p*physical.mean(2)).sum(1).mean()
                require(abs(reproduced-actual[item])<1e-8,"Independent forced-mixture value reproduction failed")
            labels.append(key)
            values.append([fold["free_parent_observed_mean"],actual["parent_same_intervention_value"],actual["candidate_value"],
                           fold["measured_potentials"]["160"]["oracle_mean_ticks"]])
    metrics=np.asarray(values)
    fig,ax=plt.subplots(figsize=(8.4,4.55))
    fig.patch.set_facecolor("#f6f8fc")
    ax.set_facecolor("#f6f8fc")
    fig.suptitle("Two genuine TH07 direction intervention credits",x=.105,ha="left",fontsize=15,weight="bold",color="#183148")
    x=np.arange(len(labels))
    arms=("Measured free parent","Forced parent mixture","Forced learned mixture","Best measured fixed direction")
    for i,(name,color) in enumerate(zip(arms,("#74889c","#676fa1","#b26051","#118577"),strict=True)):
        bars=ax.bar(x+(i-1.5)*.18,metrics[:,i],width=.155,label=name,color=color)
        ax.bar_label(bars,fmt="%.1f",fontsize=8,padding=3)
    ax.set_xticks(x,labels)
    ax.set_ylim(0,215)
    ax.set_ylabel("Contact-free native ticks capped at 160")
    ax.legend(loc="upper center",ncols=2,frameon=False,fontsize=8)
    ax.axhline(160,color="#aebcc9",ls="--",lw=.8)
    ax.grid(axis="y",alpha=.2)
    ax.set_axisbelow(True)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    fig.text(.105,.02,"t2200 anchors · independent credit held in each fit · two paired RNG streams per direction",color="#46647d",fontsize=8.5)
    fig.tight_layout(rect=(.025,.061,.975,.91))
    fig.savefig(output,dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("report-path","npz-path","predictions","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(**vars(parser.parse_args()))
