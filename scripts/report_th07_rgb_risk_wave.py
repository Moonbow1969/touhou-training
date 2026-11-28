"""Plot source-wise paired risk scores from a completed TH07 live RGB wave."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.fit_th07_contact_rgb_ladder import load
from scripts.fit_th07_focus_only import write
from scripts.th07_retail_fragment_intake import require, sha


ARMS=("intercept","gray","rgb")
COLORS=("#97a9b9","#677ca6","#168678")


def run(root):
    report=load(root/"report.json")
    require(report["predictions_sha256"]==sha(root/"held-physical-probabilities.npz")
            and report["checkpoint_sha256"]==sha(root/"matched-risk-probes.pt"),"Original risk fit artifacts differ")
    genuine=[r for r in report["source_admission"] if r["risk_role"]=="train"]
    fold_rows=[report["folds"][str(r["seed"])] for r in genuine]
    require(len(fold_rows)>=4 and all(f["evaluation_role"]=="held TRAIN origin" for f in fold_rows),"Need signed whole-original estimates")
    fig,grid=plt.subplots(2,2,figsize=(9.0,6.1))
    fig.patch.set_facecolor("#f6f8fc")
    fig.suptitle("Predicting native TH07 contacts from synchronized RGB",fontsize=16,weight="bold",color="#142f46",x=.12,ha="left")
    thresholds=[.05,.10,.20]
    false_rate={}
    for i,(axes,horizon) in enumerate(zip(grid,("32","64"),strict=True)):
        false_rate[horizon]={}
        for arm in ARMS:
            source_scores=[r["arms"][arm]["scores"][horizon] for r in fold_rows]
            limits=[]
            for j,v in enumerate(thresholds):
                stats=[r["fixed_thresholds"][j] for r in source_scores]
                require(all(s["threshold"]==v for s in stats),"Calibration thresholds changed")
                limits.append(dict(threshold=v,detected_events=sum(s["events_detected"] for s in stats),
                                   eligible_events=sum(r["eligible_contact_events"] for r in source_scores),
                                   flagged_background=sum(s["background_above"] for s in stats),
                                   background_decisions=sum(s["background_decisions"] for s in stats)))
            false_rate[horizon][arm]=limits
        for ax,metric,label in zip(axes,("nll","average_precision"),("NLL · lower is better","Average precision · higher is better"),strict=True):
            ax.set_facecolor("#f6f8fc")
            ax.set_title(f"Next {horizon} original ticks",fontsize=11,loc="left",weight="bold")
            for j,(arm,color) in enumerate(zip(ARMS,COLORS,strict=True)):
                values=[f["arms"][arm]["scores"][horizon][metric] for f in fold_rows]
                values=[v for v in values if v is not None]
                if not values:
                    continue
                jitter=np.linspace(-.10,.10,len(values))
                ax.scatter(j+jitter,values,s=24,color=color,alpha=.67)
                ax.scatter(j,np.mean(values),s=45,color="#142f46",marker="D",zorder=3)
            ax.set_ylabel(label,fontsize=9)
            ax.set_xticks((0,1,2),("Fitted constant","Legacy gray","RGB96"),fontsize=8)
            ax.set_xlim(-.4,2.4)
            ax.grid(axis="y",alpha=.24)
            for spine in ("top","right"):
                ax.spines[spine].set_visible(False)
        if i==0:
            for ax in axes:
                ax.tick_params(axis="x",labelbottom=False)
    count=sum(r["eligible"] for r in genuine)
    fig.text(.119,.016,f"{len(genuine)} held original folds · {count:,} strictly qualified decisions · diamonds are means across originals",
             fontsize=9,color="#4d667f")
    fig.tight_layout(rect=(.023,.04,.98,.94),h_pad=1.0,w_pad=1.2)
    figure=root/"risk-by-held-original.png"
    fig.savefig(figure,dpi=168,bbox_inches="tight")
    plt.close(fig)
    write(root/"fixed-thresholds-pooled.json",dict(fit_report_sha256=sha(root/"report.json"),held_originals=len(genuine),
           pooled_pairs=count,figure_sha256=sha(figure),horizons=false_rate,
           separate_external_241=report["folds"]["21771241"]["arms"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    run(cli.parse_args().root)
