"""Attribute unavailable external read-age one to the same original's observer evidence."""
from pathlib import Path
from collections import Counter
import argparse,json,tarfile
import numpy as np
from verify_retry_source import REC,load,save
def run(study):
    cases=[]
    for lane in load(study/'protocol.json')['lanes']:
        seed=lane['seed'];out=study/'scores'/str(seed);raw=study/'raw'/f'{seed}-parent'
        external=load(out/'actor-ack-windows.json')
        base={r['tick']:r for r in load(out/'per-window.json') if r['analysis']=='payload_ready/before_inference_ns/single_plus_verified_reread'}
        with tarfile.open(raw/'display-source.tar.gz','r|gz') as z:
            for f in z:
                if f.name.removeprefix('./')=='display-receipts.bin':
                    samples=list(REC.iter_unpack(z.extractfile(f).read()));break
        missing=[x for x in external if x['status']!='observed']
        reasons=Counter();rows=[]
        for row in missing:
            t=row['tick'];target=t-1
            near=[m for m in samples if m[4]<=target<=m[9]]
            if base[t]['status']=='paired':why='producer_payload_ready_but_actor_received_older_slot'
            elif any(not m[21] and m[4]!=m[9] for m in near):why='server_certified_read_spans_target_native_tick'
            elif near:why='native_or_wire_certificate_unavailable'
            else:why='no_observed_read_brackets_target_native_tick'
            reasons[why]+=1
            rows.append(dict(decision_tick=t,desired_native_tick=target,actor_observed_native_tick=row.get('found_native_tick'),cause=why,nearest_ordinal_triplets=[[m[0],m[4],m[9]] for m in near]))
        durations=[(m[17]-m[16])/1e6 for m in samples if not m[19]]
        info=dict(seed=seed,host=lane['host'],missing=len(missing),reasons=reasons,xread_ms_p10_p50_p90_p99=np.quantile(durations,[.1,.5,.9,.99]).round(3).tolist(),missed_rows=rows)
        save(out/'unavailable-diagnosis.json',info);cases.append({k:v for k,v in info.items() if k!='missed_rows'})
    save(study/'cross-host-timing.json',cases)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);run(p.parse_args().study)
