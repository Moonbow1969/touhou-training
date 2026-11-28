"""Summarize native observer latency, actuator timing and custody without pooling replayed prefixes."""
from pathlib import Path
import csv,hashlib,io,json,tarfile,sys
import numpy as np

def quant(x):
    a=np.asarray(x)/1e6
    return {'count':len(x),'p50_ms':float(np.median(a)),'p95_ms':float(np.quantile(a,.95)),'max_ms':float(a.max())}

def evaluate(d):
    p=d/'native-full-route.tgz';reg=json.loads((d/'registration.json').read_bytes())
    reports={};lat=[];pause=[];first_acks=[];subsequent_acks=[]
    with tarfile.open(p) as z:
        idx={m.name.removeprefix('./'):m for m in z.getmembers() if m.isfile()}
        for arm in reg['branch_order']:
            records=[json.loads(l) for l in z.extractfile(idx[arm+'/decisions.ndjson']).read().splitlines()]
            act={v['tick']:v for v in records if 'applied_mask' in v}
            with tarfile.open(fileobj=io.BytesIO(z.extractfile(idx[arm+'/raw.tgz']).read())) as a:
                fields={m.name.removeprefix('./'):m for m in a.getmembers() if m.isfile()}
                def csvrows(n):return list(csv.DictReader(io.TextIOWrapper(a.extractfile(fields[n]))))
                summary={k:int(v) for k,v in csvrows('observer-distribution.csv')[0].items()}
                applied=[r for r in csvrows('applied.csv') if int(r['camera_tick']) in act]
                pkt=[int(r['apply_ns'])-act[int(r['camera_tick'])]['ns'] for r in applied]
                holds=[int(r['resume_ns'])-int(r['freeze_start_ns']) for r in applied]
                live=csvrows('native-input.csv')
                by={}
                for r in live:
                    tick=int(r['tick'])
                    if records[0]['tick']<=tick<=records[-1]['tick']:
                        by.setdefault(tick,[]).append(int(r['ns']))
                observed=sorted(by)
                transitions=[(t,u,by[u][0]-by[t][-1]) for t,u in zip(observed,observed[1:])]
                require=len(act)==len(applied) and min(pkt)>=0 and min(holds)>=0
                assert require
                lat.extend(pkt);pause.extend(holds)
                assert int(applied[0]["camera_tick"])==records[0]["tick"]
                first_acks.append(pkt[0]);subsequent_acks.extend(pkt[1:])
                reports[arm]=dict(original_gather_full_prefix_and_this_suffix=summary, distinct_observed_live_tick_count=len(observed),
                                  largest_distinct_live_tick_stride=max(u-t for t,u,_ in transitions),
                                  suffix_packet_to_ack=quant(pkt),suffix_frozen_to_resume=quant(holds))
    timing=json.loads((d/'physical-timing.json').read_bytes());aff=json.loads((d/'thread-lifecycle.json').read_bytes());closed=json.loads((d/'closed.json').read_bytes())
    info=json.loads((d/'private-snapshot-custody.json').read_bytes())
    return dict(seed=reg['seed'],scope='Original synchronous-native-read histogram measured separately at each true end; each restored suffix includes the same replayed prefix counters. Per-action latency below counts only the 21 distinct physical suffixes.',
                registered_archive_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),original_suffix_actions=len(lat),native_packet_timestamp_to_ack=quant(lat),first_restored_camera_to_ack=quant(first_acks),all_post_anchor_camera_to_ack=quant(subsequent_acks),frozen_to_resume=quant(pause),
                observer_p999_upper_ms_range=[min(r['original_gather_full_prefix_and_this_suffix']['p999_upper_ns'] for r in reports.values())/1e6,max(r['original_gather_full_prefix_and_this_suffix']['p999_upper_ns'] for r in reports.values())/1e6],
                max_observed_native_read_ms=max(r['original_gather_full_prefix_and_this_suffix']['max_ns'] for r in reports.values())/1e6,
                physical_save_ms=timing['live_save_ms'],restore_median_ms=timing['restore_median_ms'],
                kernel_mask_samples=aff['total_samples'],mask_mismatches=aff['samples_with_any_affinity_mismatch'],
                private_source_sha256=info['private_source_and_durable_sha256'],qemu_img_check_errors=info['qemu_img_check']['check-errors'],
                physical_source_closed=closed,branch_measurements=reports)
if __name__=='__main__':
    d=Path(sys.argv[1]);out=evaluate(d)
    (d/'observer-latency-and-custody.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k not in ('branch_measurements','scope','private_source_sha256','registered_archive_sha256')})
