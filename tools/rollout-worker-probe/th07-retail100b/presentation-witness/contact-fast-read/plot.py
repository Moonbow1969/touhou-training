"""A compact source-level effect and throughput summary."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def draw(study):
    rows=json.loads((study/'six-originals.json').read_bytes())['per_source']
    rows=sorted(rows,key=lambda r:(r['host'],r['seed']))
    fig,axes=plt.subplots(1,2,figsize=(9.6,4.1),sharey=True,gridspec_kw={'width_ratios':[1.15,1]})
    for i,r in enumerate(rows):
        color='#157267' if r['host']=='accelerator' else '#815326'
        near=r['precontact_tv'];allr=r['all_tv']
        if near['mean_tv'] is not None:
            axes[0].plot([100*allr['mean_tv'],100*near['mean_tv']],[i,i],color=color,alpha=.45)
            axes[0].scatter(100*near['mean_tv'],i,marker='o',s=43,color=color)
        axes[0].scatter(100*allr['mean_tv'],i,marker='x',s=35,color=color)
        axes[1].barh(i,r['terminal'],color=color,alpha=.73,height=.46)
        axes[1].text(r['terminal']+100,i,f"{r['spares_bombs_end'][0]} / {r['spares_bombs_end'][1]}",va='center',fontsize=8)
    labels=[f"{r['host'].title()} · {str(r['seed'])[-3:]}  (n={r['precontact_tv']['n']})" for r in rows]
    axes[0].set_yticks(range(len(rows)),labels);axes[0].invert_yaxis();axes[0].set_xlabel('Joint action total variation (%)')
    axes[1].set_xlabel('Original Stage 1 terminal tick');axes[1].set_xlim(0,max(r['terminal'] for r in rows)*1.24)
    axes[0].set_title('● 8–32 ticks before contact   × all exact contexts',fontsize=10);axes[1].set_title('Labels show final spares / Bombs',fontsize=10)
    for ax in axes:
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Two passive cameras during six original TH07 Normal games',fontsize=14)
    fig.tight_layout();fig.savefig(study/'six-originals.png',dpi=155,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':
    import sys
    draw(Path(sys.argv[1]))
