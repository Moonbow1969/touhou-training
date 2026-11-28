"""Combine six frozen ordinary originals and cluster uncertainty by native credit."""
from pathlib import Path
import numpy as np
from verify_retry_source import digest,load,save,require
def main():
    d=Path.cwd()/'outputs/touhou-vision-261126'
    roots=[d/('th07-ordinary-contact-fast-read-'+x) for x in ('pilot','extension')]
    reports=[load(r/'joint-summary.json') for r in roots];rows=[c for q in reports for c in q['originals']]
    require(sorted(r['seed'] for r in rows)==list(range(21770633,21770639)),'six distinct credits')
    domains=['accelerator','endeavor'];counts={h:len([r for r in rows if r['host']==h]) for h in domains};require(set(counts.values())=={3},'three independent credits per physical host')
    summary={};rng=np.random.default_rng(21770637)
    for metric in ('all_contexts','precontact'):
        n=sum(r[metric]['n'] for r in rows);mean=sum(r[metric]['sum_tv'] for r in rows)/n if n else None
        selected=[r[metric]['mean_tv'] for r in rows if r[metric]['n']];hosted=[];unknown=0
        for h in domains:
            group=[r for r in rows if r['host']==h]
            hosted.append(np.array([[r[metric]['n'],r[metric]['sum_tv']] for r in group]))
        samples=sum(g[rng.integers(0,len(g),(5000,len(g)))].sum(1) for g in hosted)
        valid=samples[:,0]>0;v=samples[valid,1]/samples[valid,0]
        ukey='all_unknown' if metric=='all_contexts' else 'unknown_camera_among_witnessed_precontact';unknown=sum(r[ukey] for r in rows)
        summary[metric]=dict(exact_windows=n,mean_by_window=mean,independent_originals_with_support=len(selected),mean_of_original_means=float(np.mean(selected)) if selected else None,source_bootstrap_95=np.quantile(v,[.025,.975]).tolist() if len(v) else None,bootstrap_description='Resample three credits within each of two hosts; 5000 draws. Exploratory interval with only six whole games.',missing_known_opportunities=unknown,range_if_missing_TV_zero_or_one=[mean*n/(n+unknown),(n*mean+unknown)/(n+unknown)] if n else None)
    save(roots[-1]/'six-originals.json',dict(role='train',arms=['frozen-legacy-parent'],per_source=[dict(seed=r['seed'],host=r['host'],terminal=r['actual']['terminal_tick'],stage2=r['stage2'],spares_bombs_end=r['final_stock'],bombs_spent=r['bombs_spent'],contact_results=r['contact_disposition_counts'],ack=r['ack'],opportunities=r['opportunities'],active_ticks_s=r['actual']['native_ticks_per_s'],all_tv=r['all_contexts'],precontact_tv=r['precontact']) for r in rows],physical_stage2=sum(r['stage2'] for r in rows),physical_credits=len(rows),contacts=sum(len(r['direct_contacts']) for r in rows),status={h:[r['admitted'] for r in rows if r['host']==h] for h in domains},metrics=summary,study_sha256={r.name:digest((r/'joint-summary.json').read_bytes()) for r in roots}))
if __name__=='__main__':main()
