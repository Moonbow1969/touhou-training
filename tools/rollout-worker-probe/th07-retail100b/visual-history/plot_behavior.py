"""Render four native time windows with the observed denominators."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from native_mechanism import run
from score_history import read,sha

def finish(study,template,repo):
    data=run(study,template,repo)
    (study/"native-focus-and-switching.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    bins=list(data["human_reference_native_focus_counts"])
    labels=["1–1,999","2,000–3,999","4,000–5,799","After Letty\n(up to 384 ticks)"]
    total={}
    for arm in ("current","wide"):
        vals=[]
        for k in bins:
            rows=[r["intervals"][k] for r in data["individual"] if r["arm"]==arm and r["intervals"][k] is not None]
            x=sum(r["native_focus_ticks"] for r in rows);n=sum(r["exposure_native_ticks"] for r in rows)
            vals.append(dict(focus=x,ticks=n,credits=len(rows),rate=x/n if n else None,move_switched=sum(r["requested_move_switches"] for r in rows),decision_transitions=sum(r["four_tick_decision_transitions"] for r in rows)))
        total[arm]=vals
    x=np.arange(len(bins));width=.25
    fig,ax=plt.subplots(figsize=(9.0,4.8),layout="constrained")
    for i,(name,color) in enumerate([("Human replay","#636a65"),("Current","#247595"),("Wide","#c67d31")]):
        values=[v[0]/v[1] for v in data["human_reference_native_focus_counts"].values()] if i==0 else [r["rate"] if r["rate"] is not None else np.nan for r in total[name.lower()]]
        bars=ax.bar(x+(i-1)*width,np.asarray(values)*100,width=width,color=color,label=name)
        for b,v in zip(bars,values):
            if np.isfinite(v):ax.text(b.get_x()+width/2,b.get_height()+1,f"{v*100:.1f}",ha="center",fontsize=8)
    ax.spines[["top","right"]].set_visible(False);ax.set_ylabel("Native ticks holding Focus (%)");ax.set_xticks(x,labels)
    ax.set_ylim(0,max(80,ax.get_ylim()[1]+6));ax.legend(frameon=False);ax.set_title("Normal Reimu A · Focus over observed Stage 1 time")
    fig.savefig(study/"native-focus-by-window.png",dpi=165)
    p=study/"README.md";text=p.read_text(encoding="utf8").split("## Native Focus and movement")[0].rstrip()
    text+="\n\n## Native Focus and movement\n\n"
    text+="These post-dispatch windows use the physically recorded Stage 1 controller words. Each numerator is the number of Focus-held native ticks; each denominator is the observed exposure. The original human reference covers eight authors. Counts after Letty can include shorter exposure in a game that ended early.\n\n"
    text+="| Original tick range | Eight humans | Current | Wide |\n|---|---:|---:|---:|\n"
    for i,k in enumerate(bins):
        h=data["human_reference_native_focus_counts"][k]
        vals=[f"{h[0]:,}/{h[1]:,}"]
        for name in ("current","wide"):
            v=total[name][i];vals.append(f"{v['focus']:,}/{v['ticks']:,}" if v["ticks"] else "Unavailable")
        text+="| "+labels[i].replace("\n"," ")+" | "+" | ".join(vals)+" |\n"
    text+="\n![Original recorded Focus by Stage 1 tick](native-focus-by-window.png)\n\n"
    text+="The detailed JSON also reports the common exposure of both policies within each seed, true losses by tick 2,000, and directional changes per exact four-tick decision and per adjacent native word.\n"
    p.write_text(text,encoding="utf8",newline="\n")
    return total
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    for name in ("study","template","repo"):p.add_argument(name,type=Path)
    a=p.parse_args();print(json.dumps(finish(**vars(a))))

