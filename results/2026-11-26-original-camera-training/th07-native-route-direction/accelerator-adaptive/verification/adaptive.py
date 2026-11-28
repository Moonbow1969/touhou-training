"""Prospective causal-band Accelerator runner. Existing fixed cohorts retain their own closure and membership."""
from pathlib import Path
import hashlib,json,shutil,sys,time,os
g=Path(__file__).resolve().parent
old=g.parent/"scientific-route-accelerator";sys.path.insert(0,str(old));import enrichment as z
from enrichment import u,root_proofs,independent_source
window=u.r/"work/th07-route-scientific/future-window"
sys.path.insert(0,str(window));import verify_windowed as verify
P=u.r/"work/th14-rl/results/2026-11-26-original-camera-training/th07-native-route-direction/adaptive-scientific-acquisition.json"
expected="d3c6b363182c798d21804d5f40582795f1c34e84f354784276cafae8757fc6a2";assert u.sha(P.read_bytes())==expected
P0=json.loads(P.read_bytes())
rows=[x for x in P0["sources"] if x["host"]=="accelerator"];outmeta=u.root/"accelerator-adaptive";outmeta.mkdir(exist_ok=True)
def scoped(i):
    q=rows[i];seed=q['credit_id'];return seed,f'ra{i+1}',24451+i,g/str(seed),u.outroot/str(seed)
u.expect=rows;u.scoped=scoped;root_proofs.scoped=scoped;z.scoped=scoped
z.g=g
# All fixed-gate threshold checks in the underlying original launcher remain enforced.
original_clone=u.clone
def clone(i):
    original_clone(i)
    _,_,_,case,o=scoped(i);p=case/"guest_admin.py"
    # Same folder depth as fixed supplementary; exact retail/installation hashes are rechecked by the pristine launcher.
    assert 'repo=work.parents[4]' in p.read_text()
u.clone=clone
original_names=u.names
def names():return original_names()+['phase_clock.py']
u.names=names
def prereg(i):
    row=rows[i];seed,tag,port,case,o=scoped(i);case.mkdir(exist_ok=True);o.mkdir(exist_ok=True)
    band=row["anchor_window"]
    reg=z.make_reg(seed,band[0],port);reg.pop('supplemental_plan_sha256')
    reg.update(adaptive_scientific_plan_sha256=expected,prospective_band=band,selector_sha256=u.sha((window/'phase_clock.py').read_bytes()),selection_method="first-known-native-stable-in-predeclared-band",nominal_band_lower=band[0],nominal_band_upper=band[1],anchor_ticks=band,portable_verifier_sha256=u.sha((window/'verify_windowed.py').read_bytes()))
    for n in ("reforward.py","route_contract.py"):shutil.copyfile(z.common/n,case/n)
    shutil.copyfile(window/'policy_windowed.py',case/'policy.py');shutil.copyfile(window/'phase_clock.py',case/'phase_clock.py')
    reg['policy_code_sha256']={n:u.sha((case/n).read_bytes()) for n in ('policy.py','phase_clock.py','route_contract.py','reforward.py')}
    assert reg['policy_code_sha256']['policy.py']=='f4b7268495980b1733614f201068658dbe9e0cab9fcdd9463e71da2177c4dcd6'
    dest=o/'registration.json'
    if dest.exists():assert json.loads(dest.read_bytes())==reg
    else:u.dump(dest,reg)
def host_index():
    res=[]
    for i,row in enumerate(rows):
        seed,tag,port,case,o=scoped(i);x=dict(seed=seed,nominal_band=row["anchor_window"],source_status='not-launched')
        if (o/'disposition.json').is_file():
            d=json.loads((o/'disposition.json').read_bytes());x.update(source_status='no-anchor',scope=d['source_disposition'],last_tick=d['last_observation'].get('tick'),archive_sha256=d['archive_sha256'])
        if (o/'physical-native-check.json').is_file():
            d=json.loads((o/'physical-native-check.json').read_bytes());x.update(source_status='qualified' if d.get('qualified') else 'excluded',true_anchor=d.get('anchor_tick'),preferences=d.get('direction_preferences',[]),issues=d.get('issues',{}),duplicate=d.get('duplicate',{}),candidate_count=d.get('checked_candidate_count'),archive_sha256=json.loads((o/'raw-closure.json').read_bytes())['archive_sha256'])
        if (o/'reversible-vm-closure.json').exists():x['cold_reopen_verified']=True
        if (o/'root-policy-reforward-v2.json').exists():x['host_root_reforward_sha256']=u.sha((o/'root-policy-reforward-v2.json').read_bytes())
        res.append(x)
    u.dump(outmeta/'host-intake.json',dict(host='accelerator',adaptive_plan_sha256=expected,sources=res))
def main():
    for i in range(4):prereg(i)
    host_index()
    print('A adaptive 4 registrations sealed',[(q['credit_id'],u.sha((scoped(i)[4]/'registration.json').read_bytes())) for i,q in enumerate(rows)],flush=True)
    while not (u.root/'accelerator-replenishment/stop.json').exists():
        if (u.root/'accelerator-replenishment/resource-guard.json').exists():print("Fixed predecessor blocked; do not reserve another game.",flush=True);return
        time.sleep(3)
    for i,row in enumerate(rows):
        seed,tag,port,case,o=scoped(i);good=z.allowed_groups()
        if len(good)>=8:
            u.dump(outmeta/'stop.json',dict(reason='eight-independent-sources',qualified=good,remaining=[x['credit_id'] for x in rows[i:]]));break
        m,k=map(int,u.remote("awk '/MemAvailable:/{print $2}' /proc/meminfo; df -Pk /var/tmp | awk 'NR==2{print $4}'").decode().split())
        u.dump(o/'preflight-resource.json',dict(available_memory_kib=m,free_disk_kib=k,need_memory_kib=11534336,need_disk_kib=100663296,prior_qualified=good))
        if m<11534336 or k<100663296:
            u.dump(outmeta/'resource-guard.json',dict(seed=seed,available_memory_kib=m,free_disk_kib=k,remaining=[x['credit_id'] for x in rows[i:]]));return
        u.launch(i)
        if (o/'raw-closure.json').is_file():
            rpt=verify.inspect(o/'native-full-route.tgz',u.sha((o/'registration.json').read_bytes()))
            u.dump(o/'physical-native-check.json',rpt)
            # Local physical verifier uses the literal observed pivot for new adaptive registrations.
            try:
                from independent_dynamic import run
                run(o)
            except (KeyError,AssertionError,ValueError,IndexError) as exc:u.dump(o/'independent-incomplete-source.json',dict(error=repr(exc),frozen_shared_issues=rpt.get('issues',{})))
            if rpt.get('qualified'):root_proofs.produce(i)
            rawsha=json.loads((o/'raw-closure.json').read_bytes())['archive_sha256']
        else:rawsha=json.loads((o/'disposition.json').read_bytes())['archive_sha256']
        z.retire(i,rawsha);host_index()
    else:u.dump(outmeta/'stop.json',dict(reason='four-assigned-sources-closed',qualified=z.allowed_groups(),remaining=[]))
if __name__=='__main__':main()
