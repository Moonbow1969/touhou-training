"""Study-level join of an ordinary pre-forward ACK and a separately observed actual collision."""
import argparse,json,struct,sys,tarfile,zlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from score import score as actor_ack, runtime
from verify_retry_source import REC,load,save,require,digest
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'work/th14-rl'))
from scripts.score_th07_ordinary_contact_training import work as contacts
from scripts.diagnose_th07_shadow_policy_sensitivity import normalize,joint
from scripts.th07_retail_fragment_intake import PARENT,sha

def one(study,lane,actor):
    seed=lane['seed'];out=study/'scores'/str(seed);out.mkdir(exist_ok=True,parents=True)
    case=study/'raw'/f'{seed}-parent';protocol=sha(study/'protocol.json')
    previous=study.parent/'th07-ordinary-age1-retry-21770613'
    disposition=load(case/'disposition.json')
    if disposition['status']!='verified' or not (case/'display-custody.json').exists():
        return dict(seed=seed,host=lane['host'],admitted=False,physical_disposition=disposition['status'],reason='whole original or display evidence not qualified')
    actor_ack(study,previous,seed)
    if not (out/'contact.json').exists():
        source=contacts(case,protocol,lane,out);save(out/'contact.json',source)
    else:source=load(out/'contact.json')
    ack=load(out/'actor-ack-result.json');seen=load(out/'actor-ack-windows.json')
    if not source['contact_input_qualified']:
        return dict(seed=seed,host=lane['host'],admitted=False,reason='direct contact source unknown',original=ack)
    onsets=source['direct_contact_events']
    payloads={}
    with tarfile.open(case/'display-source.tar.gz','r|gz') as z:
        for entry in z:
            n=entry.name.removeprefix('./')
            if entry.isfile() and n in ('frames.z','display-receipts.bin'):payloads[n]=z.extractfile(entry).read()
    hset={r['packet_sha256']:r['tick'] for r in seen if r['status']=='observed'}
    new={}
    for m in REC.iter_unpack(payloads['display-receipts.bin']):
        if not m[22]:continue
        raw=zlib.decompress(payloads['frames.z'][m[23]:m[23]+m[22]])
        h=digest(REC.pack(*m)+raw)
        if h in hset:new[hset[h]]=raw[:10752]
    require(len(new)==len(hset),'every actual ACK found')
    with np.load(case/'policy-trace.npz') as z:
        legacy={int(t):g.tobytes() for t,g in zip(z['native_tick'],z['frames'],strict=True)}
    actual=sorted(t for t in new if t-4 in new)
    require(len(actual)==ack['paired_current_previous'],'t-4 controls')
    all_ticks=sorted(int(r['tick']) for r in seen)
    all_tset=set(all_ticks);enrolled=[t for t in all_ticks if t-4 in all_tset]
    risk={t for t in enrolled if any(8<=h['contact_tick']-t<=32 for h in onsets)}
    effects=[]
    with torch.inference_mode():
        for b in range(0,len(actual),64):
            group=actual[b:b+64]
            def evaluate(bank):
                xyz=torch.stack([normalize(bank,t) for t in group])
                return joint([x.double().softmax(1) for x in actor(xyz)[:4]])
            tv=((evaluate(new)-evaluate(legacy)).abs().sum(1)/2).tolist()
            for t,v in zip(group,tv,strict=True):effects.append(dict(tick=t,joint_tv=v,confirmed_contact_8_to_32=t in risk))
    near=[r for r in effects if r['confirmed_contact_8_to_32']]
    def stats(r):
        vs=[x['joint_tv'] for x in r];return dict(n=len(vs),sum_tv=sum(vs),mean_tv=float(np.mean(vs)) if vs else None)
    save(out/'joint-effect.json',effects)
    result=dict(seed=seed,host=lane['host'],admitted=bool(ack['availability']>=.95 and actual),direct_contacts=onsets,contact_disposition_counts=Counter(h['disposition'] for h in onsets),actual=ack['actual_runtime'],stage2=ack['stage2'],initial_stock=ack['initial_stock'],final_stock=ack['final_stock'],bombs_spent=ack['bombs_spent'],misses=ack['misses'],
                ack=ack['independently_observed_by_actor'],opportunities=ack['all_registered_decisions'],ack_coverage=ack['availability'],ack_latency_ms=ack['consumer_open_read_check_hash_ms'],native_contact_coverage=source['exact_direct_native_ticks'],direct_reader_measurement_us=source['measurement_cost_us'],
                all_contexts=stats(effects),all_unknown=len(enrolled)-len(effects),precontact=stats(near),unknown_camera_among_witnessed_precontact=len(risk)-len(near),
                contact_scope="Direct 0 to 2, same original replay bit 0x2 at that tick. Other events or times without sufficient direct evidence remain unclassified; per-credit mean TV is descriptive.",
                sha_contact_receipt=sha(out/'contact.json'),sha_actual_camera=sha(out/'actor-ack-result.json'),sha_effects=sha(out/'joint-effect.json'),raw_bytes=ack['raw_bytes'])
    old_seed=21770621 if lane['host']=='accelerator' else 21770622
    result['same_host_prior_contact_only_runtime']=runtime(study.parent/'th07-ordinary-contact-train'/'raw'/f'{old_seed}-parent')
    save(out/'joined.json',result)
    return result

def run(study):
    plan=load(study/'protocol.json')
    checkpoint=study.parent/'chained-six-game-ppo/policy/policy.ts';require(sha(checkpoint)==PARENT==plan['actor_sha256'],'original actor')
    torch.set_num_threads(1);model=torch.jit.load(str(checkpoint),map_location='cpu').eval()
    reports=[]
    for lane in plan['lanes']:
        cached=study/'scores'/str(lane['seed'])/'joined.json'
        if cached.exists():
            r=load(cached);case=study/'raw'/f"{lane['seed']}-parent";out=cached.parent
            require(r['seed']==lane['seed'] and r['host']==lane['host'] and load(case/'source-transfer.json')['protocol_sha256']==sha(study/'protocol.json'),'cached role/build')
            require(r['sha_effects']==sha(out/'joint-effect.json') and r['sha_contact_receipt']==sha(out/'contact.json') and r['sha_actual_camera']==sha(out/'actor-ack-result.json'),'cached evidence')
            reports.append(r)
        else:reports.append(one(study,lane,model))
    def pool(key):
        x=[r[key] for r in reports if r.get(key)];n=sum(s['n'] for s in x)
        src=[s['mean_tv'] for s in x if s['n']];return dict(cases_with_support=len(src),known_contexts=n,mean_across_contexts=sum(s['sum_tv'] for s in x)/n if n else None,equally_weighted_original_mean=float(np.mean(src)) if src else None)
    summary=dict(originals=reports,all_contexts=pool('all_contexts'),precontact=pool('precontact'),registration_sha256=sha(study/'protocol.json'))
    save(study/'joint-summary.json',summary)
    if any(r['seed'] in (21770637,21770638) for r in reports):
        save(study/'pilot-gate.json',dict(both_exact=all(r['admitted'] for r in reports),seeds=[r['seed'] for r in reports],summary_sha256=sha(study/'joint-summary.json')))
    print(json.dumps(dict(complete=len(reports),admitted=sum(r['admitted'] for r in reports),precontact=summary['precontact'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);run(p.parse_args().study)
