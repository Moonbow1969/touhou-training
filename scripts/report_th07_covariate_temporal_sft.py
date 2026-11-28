"""Tabulate the frozen fits and compare gray discrimination to source-held native clock alone."""
import argparse
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from scripts.fit_th07_covariate_temporal_sft import classifier_metrics, dump
from scripts.fit_th07_visual_history_sft import load, require, sha

def main(folder,alignment):
    result=load(folder/"report.json")
    folds=[load(folder/f"fold-{i}.json") for i in range(1,9)]
    tapes=[]
    for i in range(1,9):
        with np.load(folder/f"fold-{i}-visual-weights.npz",allow_pickle=False) as z:
            tapes.append({k:z[k] for k in ("held_human_tick","held_live_tick","held_human_agent_logit","held_live_agent_logit")})
    live_ticks={f["held_live"]:a["held_live_tick"] for f,a in zip(folds,tapes)}
    authors={f["author"]:a["held_human_tick"] for f,a in zip(folds,tapes)}
    bins=lambda v:np.minimum(v.astype(np.int64)//256,63)
    def mass(v):
        n=np.bincount(bins(np.concatenate(v)),minlength=64).astype(float)+1
        return n/n.sum()
    stats=[]
    for f,a in zip(folds,tapes):
        # All examples from the held live credit, including its other appearance, stay outside.
        live=mass([x for key,x in live_ticks.items() if key!=f["held_live"]])
        hum=mass([x for key,x in authors.items() if key!=f["author"]])
        lr=np.log(live/hum)
        clock=classifier_metrics(lr[bins(a["held_human_tick"])],lr[bins(a["held_live_tick"])])
        stats.append(dict(author=f["author"],held_live=f["held_live"],clock_only=clock,
                     full_gray_auc=f["domain_test"]["auc"],clock_matched_gray_auc=f["matched_clock_auc"]))
    audit=load(alignment)
    require(audit["pairs"]==208 and len(audit["originals"])==3,"Different alignment study")
    appendix=dict(role="post-fit descriptive separation of source clock and rendering",
                  paired_camera_audit=dict(file=alignment.name,sha256=sha(alignment),source_count=len(audit["originals"]),
                    **{k:audit[k] for k in ("pairs","offsets","average_mae","unique_best","any_exact")}),
                  per_author=stats,method="Equal prior, scalar native-time baseline only. 64 fixed 256-tick bins capped after t16128, +1 Laplace count per bin/domain. Both distinct source IDs excluded. Matching within shared clock bins was preregistered.",
                  clock_only_macro_auc=np.mean([r["clock_only"]["auc"] for r in stats]),
                  conclusion="Same-tick alignment usually matches native replay reproduction best; some sub-frame source rendering signal can persist. Clock matching removes coarse phase progression but cannot prove a causal occupancy ratio.")
    dump(folder/"timing-appendix.json",appendix)
    u,w=[],[]
    for f in folds:
        for key,b in (("wide_uniform",u),("wide_weighted",w)):
            b.append(f["arms"][key]["scores"]["most_agent_quartile"]["joint"])
    delta=(1-np.array(w)/u)*100
    fig,ax=plt.subplots(figsize=(8,4.2))
    order=np.arange(len(folds))
    ax.barh(order,delta,color=["#347958" if d>=0 else "#bb543f" for d in delta])
    ax.axvline(0,color="#383b3c",linewidth=.9)
    ax.axvline(3,color="#347958",linestyle="--",linewidth=1,label="3% gate per held author")
    ax.set_yticks(order,labels=[f["author"] for f in folds])
    ax.invert_yaxis()
    ax.set_xlabel("Relative reduction in Movement + Focus NLL (%)")
    ax.set_title("Most agent-like quarter of each held human replay")
    ax.legend(frameon=False,loc="lower left",bbox_to_anchor=(0,1.05))
    fig.tight_layout()
    fig.savefig(folder/"held-author-quartile.png",dpi=160)
    plt.close(fig)
    macro=result["macro_author_nll"]
    raw=["# Gray temporal imitation under domain weighting","",
         f'{sum(x["n"] for x in result["human_sources"]):,} signed expert rows from eight authors and {sum(x["n"] for x in result["live_sources"]):,} gray rows from seven complete original Stage 1 credits supplied the two domains. A whole human author and a live game were held out together. The live source for the eighth fold was also tested in the first fold.',"",
         f'The registered wide-history criterion passed for **{result["authors_above_three_percent"]}/8** authors (required at least 6). Minimum training effective-sample fraction was **{result["min_training_ess_fraction"]:.1%}** (required 20%). The gate outcome was **{result["meets_diagnostic_gate"]}**.',"",
         "| Held author | Quartile rows | Uniform joint NLL | Weighted joint NLL | Reduction | ESS / training rows |",
         "|---|---:|---:|---:|---:|---:|"]
    for i,f in enumerate(folds):
        n=f["arms"]["wide_uniform"]["scores"]["most_agent_quartile"]["n"]
        raw.append(f'| {f["author"]} | {n} | {u[i]:.4f} | {w[i]:.4f} | {delta[i]:+.2f}% | {f["weight"]["ess_fraction"]:.1%} |')
    raw.extend(["","| Wide history, equal author weight | Uniform movement | Weighted movement | Uniform Focus | Weighted Focus |",
                "|---|---:|---:|---:|---:|"])
    for key in ("all","most_agent_quartile","late","common_clock_early"):
        r=macro[key]
        raw.append(f'| {key} | {r["wide_uniform"]["movement"]:.4f} | {r["wide_weighted"]["movement"]:.4f} | {r["wide_uniform"]["focus"]:.4f} | {r["wide_weighted"]["focus"]:.4f} |')
    raw.extend(["",f'Held-domain AUC was {result["domain_auc_mean"]:.3f} from the gray features and {appendix["clock_only_macro_auc"]:.3f} from native tick alone. Even within shared 256-tick bins below tick 4000 the gray AUC was {result["common_clock_auc_mean"]:.3f}. Age alignment has a separate three-source, 208-window official replay control. Mean gray MAE was 0.634/255 at the same native tick, 4.287 one tick earlier and 4.434 one tick later. All 208 comparisons contained at least one differing pixel. The discriminator can learn both occupancy and source-rendering differences.',"",
                 "The frozen encoder used grayscale pixels and absolute four-native-tick differences. Class probability assumed equal domain priors. The SFT loss used held-out-source density odds clipped to [0.1, 10], normalized by their training mean. Both weighting arms saw identical examples, seeds and update counts. Raw RGB, native coordinates and agent actions never entered these fits. Human expert labels supplied Movement and Focus only. Ordinary-game performance remains unmeasured for these experimental residuals.",""])
    (folder/"README.md").write_text("\n".join(raw),encoding="utf-8")

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder",type=Path)
    a.add_argument("alignment",type=Path)
    z=a.parse_args()
    main(z.folder,z.alignment)
