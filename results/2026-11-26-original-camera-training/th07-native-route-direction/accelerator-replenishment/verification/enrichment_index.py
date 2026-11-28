"""Supplement-only custody index, scores, reversible QMP closure and amended clocks."""
from pathlib import Path
import os,json,hashlib,time
g=Path(__file__).resolve().parent
root=g.parents[3]/'outputs/touhou-vision-261126/th07-native-route-direction';a=root/'accelerator';out=root/'accelerator-replenishment'
seeds=(21772131,21772133,21772135,21772137,21772139,21772141)
def rd(p):return json.loads(p.read_bytes())
def sh(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def build():
    items=[]
    for seed in seeds:
        d=a/str(seed);p=d/'registration.json'
        if not p.is_file():continue
        reg=rd(p);r=dict(seed=seed,role="TRAIN",nominal_tick=3200 if seed in (21772133,21772137,21772141) else 2200,registered_tick=reg['tick'],registration_sha256=sh(p),status='registered')
        if (d/'physical-native-check.json').is_file():
            proof=d/'physical-native-check.json';z=rd(proof)
            r.update(status='qualified' if z.get('qualified') else 'excluded-native',native_check_sha256=sh(proof),qualified=bool(z.get('qualified')),preferences=z.get('direction_preferences',[]),issues=z.get('issues',{}),actual_anchor=z.get('anchor_tick'),duplicate_proof=z.get('duplicate'),archive_sha256=rd(d/'raw-closure.json')['archive_sha256'])
            r['observed_directions']={str(j):[z['branches'].get(f's{i}-d{j}',{}).get('contact_or_right_censor_ticks') for i in range(2)] for j in range(9)}
            r['native_contact_event']={str(j):[z['branches'].get(f's{i}-d{j}',{}).get('first_contact_tick') for i in range(2)] for j in range(9)}
        elif (d/'disposition.json').is_file():
            z=rd(d/'disposition.json');q=z['last_observation'];ph=q.get('phase_pair',[{},{}])[-1]
            r.update(status='no-anchor',qualified=False,last_tick=q.get('tick'),stock_end={k:ph.get(k) for k in ('state','lives','bombs','misses','power','bomb_active','border')},source_disposition=z['source_disposition'],technical=(z['source_disposition']=='prefix-excluded'),prefix_exact=z.get('prefix_action_windows_verified'),archive_sha256=z['archive_sha256'])
        elif (d/'dispatch.json').is_file():r['status']='controller-dispatched'
        if (d/'root-policy-reforward-v2.json').is_file():r['root_policy_reforward_sha256']=sh(d/'root-policy-reforward-v2.json')
        if (d/'reversible-vm-closure.json').is_file():
            c=rd(d/'reversible-vm-closure.json');r['cold_reopen_verified']=c['paused_only_cold_restore_verified'];r['closure_sha256']=sh(d/'reversible-vm-closure.json')
        items.append(r)
    z={'host':'Accelerator','supplemental_plan_sha256':'27e8fb25237824d56fb360d44fbd743cc7ae28f1f5abe0cfb1c8c9656cb65a1f','clock_amendment_sha256':'d10e09f8ea535768d11b7fc147fe8296852c1e04b9118abff4cb38bff28a6f99','sources':items}
    dest=out/'host-intake.json';new=json.dumps(z,indent=2)+'\n'
    if not dest.exists() or dest.read_text()!=new:
        t=dest.with_suffix('.temp');t.write_text(new,encoding="utf8");os.replace(t,dest)
if __name__=='__main__':
    while not (out/'stop.json').exists() and not (out/'resource-guard.json').exists():
        build();time.sleep(3)
    build()
