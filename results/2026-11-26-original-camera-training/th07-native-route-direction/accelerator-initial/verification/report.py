"""Summarize all four preregistered physical openings; null is H160 only on a strictly admitted branch."""
from pathlib import Path
import json,hashlib
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(study):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt,numpy as np
    from matplotlib.colors import Normalize
    book=json.loads((study/'host-intake.json').read_bytes());results=book['sources']
    assert all(s['status'] in ('admitted','excluded-anchor','no-anchor','verification-error') for s in results)
    fig,grid=plt.subplots(4,3,figsize=(9,10),gridspec_kw={'width_ratios':[1.1,1,1]},layout='constrained')
    fig.suptitle('TH07 ordinary Normal | first original contact after a 16-tick movement intervention',fontsize=13)
    texts=['# Four cold original TRAIN openings on Accelerator','','Every source used the same frozen four-head visual policy, two common continuation sampling streams, full ordinary starting stock, and zero Continue. Each admitted state contributed one anchor, regardless of the number of restored continuations. The experiment held the chosen movement for 16 native ticks and stopped each continuation at its first original contact or 160 ticks. In the branch interval each arm suppressed new Bombs.','','| Original source | Registered tick | Physical result | Natural first-contact lag (streams 0, 1) | Complete original action windows |','| --- | ---: | --- | --- | ---: |']
    archives=[];admitted=0;branch_cases=0;windows=0
    for i,z in enumerate(results):
        d=study/str(z['seed']);reg=json.loads((d/'registration.json').read_bytes());base=grid[i,0];base.axis('off')
        if (d/'case-directions.json').exists():
            ans=json.loads((d/'case-directions.json').read_bytes());admitted+=int(ans['all_physical_controls_qualified']);branch_cases+=1
            frames=np.fromfile(d/'anchor-rgb96.bin',np.uint8).reshape(3,112,96).transpose(1,2,0)
            base.imshow(frames,interpolation='nearest');base.set_title(f"{z['seed']} · anchor t{reg['tick']}")
            w=sum(k['native_windows_verified'] for k in ans['branch_receipts'].values());windows+=w
            texts.append(f"| {z['seed']} | {reg['tick']} | {z['status']} | {ans['free_contact_offsets']} | {w} |")
            for stream,ax in enumerate(grid[i,1:]):
                vals=[ans['direction_contact_offsets_stream0_stream1'][str(j)][stream] for j in range(9)]; arr=np.asarray([161 if v is None else v for v in vals]).reshape(3,3)
                ax.imshow(arr,cmap='cividis',norm=Normalize(0,161));ax.set_axis_off()
                ax.set_title(f"Stream {stream}, native ticks")
                for j,v in enumerate(vals):ax.text(j%3,j//3,'>160' if v is None else str(v),ha='center',va='center',color='white' if arr[j//3,j%3]<100 else 'black',fontsize=12)
            ar=d/'native-full-route.tgz'
        else:
            for ax in grid[i,1:]:ax.axis('off')
            base.text(.02,.5,f"{z['seed']}\nt{reg['tick']}\n{z['status']}",ha='left',va='center',transform=base.transAxes)
            texts.append(f"| {z['seed']} | {reg['tick']} | {z['status']} | — | — |")
            ar=d/'no-anchor-source.tgz'
        if ar.is_file():archives.append({'seed':z['seed'],'filename':ar.name,'bytes':ar.stat().st_size,'sha256':sha(ar)})
    fig.savefig(study/'source-contacts.png',dpi=135);plt.close(fig)
    texts+=['',f'{admitted} of four enrolled starts passed full source admission on this host. {branch_cases} reached a registered save point. The verifier matched {windows} actual four-tick intervention and continuation windows across these physical sources. The complete all-source and per-direction results are in host-intake.json and each enrolled receipt.','',
    'The figure shows first-contact lags for the nine movements in their standard 3 × 3 layout. Straight up is the top-center cell and neutral the middle cell. Each color value is bounded at 160 native ticks. A censored continuation is labeled >160. Each row is one independent ordinary original. These are TRAIN data, and the intervention withholds new Bombs.']
    (study/'README.md').write_text('\n'.join(texts)+'\n',encoding='utf8')
    (study/'source-archive-sha256.json').write_text(json.dumps(archives,indent=2)+'\n')
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
