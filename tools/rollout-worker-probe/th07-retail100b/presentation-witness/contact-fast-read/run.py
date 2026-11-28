"""Prospective joint passive contact and externally acknowledged native cameras."""
import argparse,hashlib,json,re,shlex,subprocess,sys,tarfile,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path.cwd()/"work/th07-route-engineering"))
import launch_ordinary_shadow as native
import launch_ordinary_contact as contact
HERE=Path(__file__).resolve().parent
BASE=native.OUTPUT/"th07-ordinary-contact-train"
SPEC={"pilot":{"accelerator":[21770637],"endeavor":[21770638]},"extension":{"accelerator":[21770633,21770635],"endeavor":[21770634,21770636]}}
CAP=120*1024**2
native.SCRATCH=HERE

def stage(host):
    chosen={key:HERE/key for key in ("render_fence","ordinary_shadow.c","fence.h")}
    target,assets,ori=native.stage_host(host,chosen)
    contact_root=native.scope(native.read(BASE/'remote.private.json')[host])
    contact_assets=native.read(BASE/'protocol.json')["host_asset_sha256"][host]
    names=['record/tool/'+n for n in ['ordinary-contact','ordinary_contact_witness.py','patch_ordinary_contact_worker.py','sample_ordinary_contact.c','snapshot_exact.h','passive_onset.c']]
    verify=' && '.join(f"test \"$(sha256sum {n} | cut -d' ' -f1)\" = {contact_assets[n]}" for n in names)
    copies=' && '.join(f"cp '{contact_root}/{n}' '{target}/{n}'" for n in names)
    play="record/tool/play_record.py";py=native.host_connection(host)[2]
    cmd=f"set -eu; cd '{contact_root}'; {verify}; {copies}; cd '{target}'; {verify}; {py} record/tool/patch_ordinary_contact_worker.py {play} {assets[play]}; sha256sum {play}"
    assets[play]=native.remote(host,cmd).split()[0]
    assets.update({n:contact_assets[n] for n in names})
    return target,assets,ori

def prepare(study,wave):
    study.mkdir(exist_ok=True)
    if (study/'protocol.json').exists():raise FileExistsError('Already registered cohort')
    if wave=='extension':
        gate=native.OUTPUT/'th07-ordinary-contact-fast-read-pilot'/'pilot-gate.json'
        if not native.read(gate)['both_exact']:raise ValueError('Await joint two-host gate')
    hosts=SPEC[wave]
    with ThreadPoolExecutor(2) as pool:results=dict(zip(hosts,pool.map(stage,hosts)))
    study.mkdir(exist_ok=True)
    native.write(study/'remote.private.json',{h:x[0] for h,x in results.items()})
    lanes=[dict(seed=s,host=h,arm='parent',role='train',sha256=native.PARENT,native_rank=1,physical_cpu_ids=[10,12,14],budget_ms=1500,action_history='none',shadow_arm_tick=128) for h,seeds in hosts.items() for s in seeds]
    native.write(study/'protocol.json',dict(role='train',type='Real Normal retail TH07 Reimu A ordinary Game Start 2 spare/3 Bomb, original six-title parent, two passive observers',actor_sha256=native.PARENT,lanes=lanes,host_asset_sha256={h:x[1] for h,x in results.items()},runtime_image={h:native.IMAGES[h] for h in hosts},exact_legacy_driver_sha256={h:x[2] for h,x in results.items()},external_ack_source_protocol=native.sha(native.OUTPUT/'th07-ordinary-external-ack-21770614'/'protocol.json'),contact_source_protocol=native.sha(BASE/'protocol.json'),byte_equivalence_smoke_sha256=native.sha(HERE/"pixel-smoke.json"),previous_registration_sha256=native.sha(native.OUTPUT/"th07-ordinary-contact-ack-pilot"/"protocol.json"),correction="Take second immutable XGetImage immediately after native commit confirmation, before converting either grayscale or HUD. Camera/kernel/2ms budget/CRC and consumer unchanged.",measurement=dict(primary='Mean joint four-head categorical TV for exact, externally ACKed current+previous camera pairs 8 through 32 inclusive native ticks before a directly witnessed original player 0→2 contact plus the original current replay bit 0x2. Compute separate per-original and per-host exposure. Only recorded actions from legacy path. Distinct nearby contacts do not duplicate a decision.',secondary='All exact pairs, contact resolution by subsequent true deathbomb or committed miss, unknown when absent; actual stock/Bomb spending, Stage2 and terminal. Preserve technical omissions.',active_start=132,storage_bytes_per_credit=CAP,selection='Two initial originals fixed now. Extend only after both whole controls/passive native contact/enrolled camera joins independently pass, regardless of effect size, score, stock or Stage2.',pilot_gate='Original controls verified, direct sidecar successfully sealed and original contact state words crossmatch, age1 acknowledged camera cover at least 95% of original decisions and exact t-4 inputs exist. Event count/effect size not an eligibility criterion.'),prior_pilot_gate=native.sha(gate) if wave=='extension' else None))
    print(native.sha(study/'protocol.json'),flush=True)

def pull_case(host,target,lane,study,digest):
    native.sync(host,[lane],study/'raw',digest,lambda _:{"target":target})
    p=study/'raw'/f"{lane['seed']}-parent"
    if not (p/'source-transfer.json').exists():return False
    disp=native.read(p/'disposition.json');side=p/'contact-observer'
    if not (side/'sidecar-transfer.json').exists():contact.take_sidecar(host,target,p,disp['contact_sidecar_sha256'])
    if (p/'display-custody.json').exists() or disp.get('shadow_deadlines_sha256') is None:return True
    route=f"{target}/record/{p.name}/presentation-shadow"
    inventory=native.remote(host,f"cd '{route}' && find . -maxdepth 1 -type f -printf '%s %f\\n'")
    files={n:int(s) for s,n in (r.split() for r in inventory.splitlines())}
    if not all(re.fullmatch(r"[\w.\-]+", n) for n in files):raise ValueError('Unexpected source member')
    count=sum(files.values())+sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and f.name!='display-source.tar.gz')
    if count>=CAP:raise ValueError('Physical storage guard')
    HOST=host
    args,server,_=native.host_connection(HOST)
    pack=p/"display-source.tar.gz"
    if not pack.exists():
        tmp=pack.with_suffix(".partial")
        with tmp.open("wb") as stream:
            subprocess.run(["ssh",*args,server,f"cd '{route}' && tar -czf - ."],stdout=stream,check=True,timeout=150)
        tmp.replace(pack)
    checks=native.remote(HOST,f"cd '{route}' && find . -maxdepth 1 -type f -exec sha256sum {{}} +")
    expected={n.removeprefix("./"):h for h,n in (s.split() for s in checks.splitlines())}
    with tarfile.open(pack) as t:
        actual={m.name.removeprefix("./"):hashlib.file_digest(t.extractfile(m),"sha256").hexdigest() for m in t if m.isfile()}
    if expected!=actual or set(expected)!=set(files):raise ValueError("Original display transfer verification failed")
    native.write(p/"display-custody.json",dict(members=actual,display_source_sha256=native.sha(pack),display_unpacked_bytes=sum(files.values()),combined_raw_bytes=count))
    print("Verified",len(files),"display files,",count,"bytes",flush=True)


    return True

def acquire(study,digest):
    _,targets,doc=native.plan(digest)
    (study/'raw').mkdir(exist_ok=True)
    def host_run(host):
        remaining=[r for r in doc['lanes'] if r['host']==host]
        deadline=time.monotonic()+2700
        while remaining and time.monotonic()<deadline:
            try:remaining=[r for r in remaining if not pull_case(host,targets[host],r,study,digest)]
            except (OSError,subprocess.SubprocessError) as e:print(host,type(e).__name__,flush=True)
            if remaining:time.sleep(4)
        if remaining:raise TimeoutError(str(remaining))
    with ThreadPoolExecutor(2) as pool:list(pool.map(host_run,targets))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('wave',choices=SPEC);p.add_argument('action',choices=['prepare','launch','collect']);p.add_argument('digest',nargs='?');a=p.parse_args()
    study=native.OUTPUT/('th07-ordinary-contact-fast-read-'+a.wave);native.STUDY=study
    if a.action=='prepare':prepare(study,a.wave)
    elif a.action=='launch':
        with ThreadPoolExecutor(2) as pool:list(pool.map(lambda h:native.launch(a.digest,h),SPEC[a.wave]))
    else:acquire(study,a.digest)
