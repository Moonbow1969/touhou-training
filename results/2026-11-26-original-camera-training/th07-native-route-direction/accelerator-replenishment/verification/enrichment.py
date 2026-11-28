from pathlib import Path
import hashlib,json,re,subprocess,sys,time,shutil,os,random
import physical as u
from physical import sha,dump,remote
import independent_source
g=Path(__file__).resolve().parent;common=u.r/"work/th07-route-scientific";sys.path.insert(0,str(common))
from route_contract import roster
from verify_route import inspect
import root_proofs
original_inputs=list(u.expect);plan=u.r/"work/th14-rl/results/2026-11-26-original-camera-training/th07-native-route-direction/accelerator-replenishment-plan.json"
expected="27e8fb25237824d56fb360d44fbd743cc7ae28f1f5abe0cfb1c8c9656cb65a1f";assert sha(plan.read_bytes())==expected
rows=json.loads(plan.read_bytes())["anchors"];outroot=u.outroot;outmeta=u.root/"accelerator-replenishment";outmeta.mkdir(exist_ok=True)
def scoped(i):
    q=rows[i];seed=q["credit_id"];case=g/str(seed);d=outroot/str(seed);return seed,f"rr{i+1}",24441+i,case,d
# Reuse the initial cohort's exact physical enrollment and verification program; replace only signed seat map/URI.
u.expect=[dict(**x,host="accelerator") for x in rows];u.scoped=scoped
root_proofs.scoped=scoped
init=u.clone
def clone(i):
    init(i)
    _,_,_,w,_=scoped(i);p=w/"start.sh";s=p.read_text().replace('"$memory_kb" -gt 7340032','"$memory_kb" -ge 11534336').replace('"$disk_kb" -gt 8388608','"$disk_kb" -ge 100663296')
    p.write_text(s,newline="\n",encoding="utf8")
u.clone=clone
def allowed_groups():
    good=set()
    for t in ("accelerator","endeavor"):
        b=u.root/t
        for p in b.glob("*/physical-native-check.json"):
            z=json.loads(p.read_bytes())
            if z.get("qualified"):good.add(int(z["seed"]))
        for p in b.glob("*/independent-native-check.json"):
            z=json.loads(p.read_bytes())
            if z.get("qualified"):good.add(int(z["seed"]))
    return sorted(good)
# Baseline compatibility: all enrichment arm metadata are derived by the identical pilot generator; only IDs and clocks are extended.
def make_reg(seed,tick,port):
    source=roster(u.cohort,21772121)
    streams=[seed*2,seed*2+1];source.update(seed=seed,credit_id=seed,tick=tick,controller_seed=seed,anchor_ticks=[tick],streams=streams,guest_loopback_port=port,supplemental_plan_sha256=expected)
    for spec in source['branches'].values():spec['sampling_seed']=streams[spec['stream']]
    repeat='s0-fixed-tape';seq=[s for s in source['branches'] if s not in ('s0-free',repeat)];random.Random(seed).shuffle(seq);source['branch_order']=['s0-free',*seq,repeat]
    source['policy_code_sha256']={n:sha((common/n).read_bytes()) for n in ('policy.py','reforward.py','route_contract.py')}
    source['resource_guard']=dict(available_memory_gib=11,free_disk_gib=96,guest_mib=1664,isolated_cpus=[28,29],inference_cpu=26,prior_guests_immutable=True)
    return source
def retire(i,archive_sha):
    seed,tag,port,w,o=scoped(i);vm=(w/"vm.private.txt").read_text().strip()
    # Independently re-check the bytes already received before allowing the owned guest to stop.
    raw=(o/"native-full-route.tgz") if (o/"raw-closure.json").exists() else (o/"no-anchor-source.tgz")
    assert hashlib.file_digest(raw.open("rb"),"sha256").hexdigest()==archive_sha
    if raw.name=="native-full-route.tgz":assert remote("cd "+vm+"/focus && sha256sum archive-"+str(seed)+".tgz").split()[0].decode()==archive_sha
    if raw.name=="no-anchor-source.tgz":
        assert remote("cd "+vm+"/focus && test ! -e no-anchor-signed.tgz && cat >no-anchor-signed.tgz && sha256sum no-anchor-signed.tgz",raw.read_bytes()).split()[0].decode()==archive_sha
    local=(g/"retire_new_guest.py").read_bytes()
    steps=remote("cd "+vm+" && test ! -e verify-closure.py && cat >verify-closure.py && sha256sum verify-closure.py",local).split()[0].decode();assert steps==sha(local)
    result=json.loads(remote("python3 "+vm+"/verify-closure.py "+vm+" "+str(seed)+" "+archive_sha));assert result["paused_only_cold_restore_verified"];dump(o/"reversible-vm-closure.json",result)
def main():
    for i,row in enumerate(rows):
        seed,tag,port,w,o=scoped(i);w.mkdir(exist_ok=True);o.mkdir(exist_ok=True)
        p=o/"registration.json";z=make_reg(seed,row['tick'],port)
        if p.exists():assert z==json.loads(p.read_bytes())
        else:dump(p,z)
        for n in ('policy.py','reforward.py','route_contract.py'):shutil.copyfile(common/n,w/n)
    print("Staged all six before prior A completion",flush=True)
    while True:
        ix=json.loads((outroot/"host-intake.json").read_bytes())
        if all(v['status'] in ('admitted','excluded-anchor','no-anchor','verification-error') for v in ix['sources']):break
        time.sleep(3)
    for i,row in enumerate(rows):
        seed,tag,port,w,o=scoped(i)
        good=allowed_groups()
        if len(good)>=8:
            dump(outmeta/"stop.json",dict(reason="target-eight",qualified=good,remaining=[x['credit_id'] for x in rows[i:]]));break
        measured=remote("awk '/MemAvailable:/{print $2}' /proc/meminfo; df -Pk /var/tmp | awk 'NR==2{print $4}'").decode().split()
        m,k=map(int,measured);dump(o/"preflight-resource.json",dict(available_memory_kib=m,free_disk_kib=k,need_memory_kib=11534336,need_disk_kib=100663296,combined_verified_preexisting_groups=good))
        if m<11534336 or k<100663296:
            dump(outmeta/"resource-guard.json",dict(seed=seed,available_memory_kib=m,free_disk_kib=k,remaining=[x['credit_id'] for x in rows[i:]]));print("RESOURCE BLOCK",seed,m,k,flush=True);return
        u.launch(i)
        if (o/'raw-closure.json').is_file():
            report=inspect(o/'native-full-route.tgz',None);dump(o/'physical-native-check.json',report)
            try:independent_source.run(o)
            except (KeyError,ValueError,AssertionError,IndexError) as e:
                dump(o/'independent-incomplete-source.json',dict(error=repr(e),shared=report['issues']))
            if report.get("qualified"):root_proofs.produce(i)
            arch=json.loads((o/'raw-closure.json').read_bytes())['archive_sha256']
        else:arch=json.loads((o/'disposition.json').read_bytes())['archive_sha256']
        retire(i,arch)
    else:dump(outmeta/"stop.json",dict(reason="roster-exhausted",qualified=allowed_groups(),remaining=[]))
if __name__=="__main__":main()
