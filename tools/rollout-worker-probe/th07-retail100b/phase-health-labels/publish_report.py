"""Build a shareable per-original summary from the sealed eight-source receipts."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def run(study,public):
    summary=json.loads((study/"summary.json").read_bytes())
    rows=summary["cases"]
    order=["nonspell1_sub38","normal_spell1_id3","nonspell2_sub39","normal_final_spell_id7"]
    figure,axes=plt.subplots(1,2,figsize=(9.2,5.15),sharey=True,layout="constrained")
    indices=np.arange(len(rows))
    for ax,phase,title,color in zip(axes,order[:2],["First nonspell","Lingering Cold"],["#2e6486","#b16238"]):
        val=[r["hp_removed"].get(phase,0) for r in rows]
        measured=[r["qualified_intervals"].get(phase,0)>0 for r in rows]
        bars=ax.barh(indices,val,color=color,height=.56)
        ax.set_xlim(0,max(max(val)*1.33,40))
        for j,bar in enumerate(bars):
            label=(f"{val[j]:,}" if measured[j] else "unobserved")
            ax.text(bar.get_width()+ax.get_xlim()[1]*.025,j,label,va="center",fontsize=8,color="#222222" if measured[j] else "#6e6e6e")
        ax.spines[["top","right","left"]].set_visible(False);ax.set_axisbelow(True);ax.grid(axis="x",alpha=.2)
        ax.set_title(title);ax.set_xlabel("Verified HP decrease")
    axes[0].set_yticks(indices,labels=[str(r["seed"])+" · "+r["origin_host"].title() for r in rows]);axes[0].invert_yaxis()
    figure.suptitle("Original TH07 Normal · observed same-phase boss damage",fontsize=13)
    figure.savefig(study/"verified-health-drops.png",dpi=160)
    md=["# Native Letty damage labels for the four-host root PPO sources","",
        f"The eight selected Normal Reimu A TRAIN originals supplied {summary['positive_hp_ticks']:,} strictly positive same-phase health changes. Of {summary['raw_rows']:,} recorded playback ticks, {summary['direct_source_matched_rows']:,} matched original consumed inputs, stock, score, player pose and state. Each accepted drop has two consecutive matched ticks, a stable boss identity and health scale, and a true original attack timer advancing by one tick before its deadline.","",
        "Ten of the original 21 credits showed the registered Letty name glyph. The selection took the deepest credit from each of the four represented hosts, then filled the eight places by descending terminal clock. The coverage below counts only intervals with both ends in an explicit recognized native phase. A dash denotes no admissible interval. All eight observations label previously collected TRAIN inputs.","",
        "| Seed | Original host | Verified ticks / observed | First nonspell HP | Lingering Cold HP | Positive ticks |",
        "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        amounts=[str(r["hp_removed"].get(p,0)) if r["qualified_intervals"].get(p,0) else "—" for p in order[:2]]
        md.append(f"| {r['seed']} | {r['origin_host'].title()} | {r['source_matched_rows']}/{r['raw_rows']} | {amounts[0]} | {amounts[1]} | {r['positive_hp_ticks']} |")
    md += ["","![Observed health drops per original source](verified-health-drops.png)","",
           "Positive amounts are lower bounds on directly witnessed damage. Missing native ticks, undocumented helper subroutines, ambiguous terminal drops, life callback transitions and timer jumps are excluded. HP loss is associated with the original action interval and can also arise from an earlier projectile or an ongoing Bomb. The data do not identify which button caused each hit.","",
           "The optional bonus-clock sensitivity retains only intervals where a secondary capture-bonus counter also advances. In the original executable that counter stops after a spell loses capture eligibility. The primary labels still require the enemy attack timer to advance and both bonus-eligibility reads to be zero whenever the bonus clock remains flat.","",
           "[Original records, per-source replays and complete verification inputs](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-eight-root-parent-letty-hp-labels.zip)",""]
    (study/"README.md").write_text("\n".join(md),encoding="utf8",newline="\n")
    public.mkdir(parents=True,exist_ok=True)
    for n in ["README.md","verified-health-drops.png","prospective-source-screen.json","protocol.json","summary.json","qualified-hp-labels.json","archive.json"]:
        shutil.copyfile(study/n,public/n)
    for r in rows:
        dest=public/str(r["seed"]);dest.mkdir(exist_ok=True)
        for n in ["hp-events.json","capture-bonus-advance-sensitivity.json","registration.json","source-custody.json"]:
            shutil.copyfile(study/dest.name/n,dest/n)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("study","public"):p.add_argument(n,type=Path)
    args=p.parse_args();run(args.study,args.public)

