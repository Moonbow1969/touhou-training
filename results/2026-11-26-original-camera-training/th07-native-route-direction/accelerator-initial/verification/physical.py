"""Allocate cold original cases without additional starts or replacements. All games are registered in central plan."""
from pathlib import Path
import sys,itertools,subprocess,hashlib,json,re,io,tarfile,time
w=Path(__file__).resolve().parent
r=w.parents[3]
base=w.parent/"ordinary-route-21772101"
sys.path.insert(0,str(w.parent/"ordinary-no-bomb-series"))
from series import remote,host
root=r/"outputs/touhou-vision-261126/th07-native-route-direction";root.mkdir(exist_ok=True)
outroot=root/"accelerator";outroot.mkdir(exist_ok=True)
cohort=r/"work/th14-rl/results/2026-11-26-original-camera-training/th07-native-route-direction/initial-cohort-plan.json"
def sha(data):return hashlib.sha256(data).hexdigest()
def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
assert sha(cohort.read_bytes())=="4ff72f6a9ab5b1f7ae6d2dd2ebdb066a751d6fdb8371b26ba30a71c316e0e1fc"
original=json.loads(cohort.read_bytes())
expect=[q for q in original["anchors"] if q["host"]=="accelerator"]
def scoped(i):
    q=expect[i];seed=q["credit_id"];tag=f"rs{i+1}";port=24435+i;case=w/str(seed);o=outroot/str(seed)
    return seed,tag,port,case,o
def preallocate():
    regions=[]
    for i,q in enumerate(expect):
        seed,tag,port,case,o=scoped(i);case.mkdir(exist_ok=True);o.mkdir(exist_ok=True)
        regions.append(dict(credit_id=seed,tick=q["tick"],source_controller=seed,continuation_seeds=[2*seed,2*seed+1],fixed_host="Accelerator",slot="sequential-host-physical-28-29",cpu_original=[28,29],cpu_inference=26,loopback_port=port,overlay_physical_limit_gib=7,guest_mib=1664,role="TRAIN",one_attempt=True,registered_prior_to_menu=True))
    obj=dict(cohort_sha256=sha(cohort.read_bytes()),sources=regions,stop="No duplicate original, ineligible native tick and preregistered failures remain. At most one active original at a time. Each prior private guest stays paused, all prior snapshots preserved.")
    f=outroot/"physical-allocation.json"
    if f.exists(): assert json.loads(f.read_bytes())==obj
    else:dump(f,obj)
    print(sha(f.read_bytes()),flush=True)
def clone(i):
    seed,tag,port,case,o=scoped(i)
    # Replace only known engineering case-specific host parameters in same successful private path family.
    for n in ("qmp.py","start.sh","guest_admin.py","stock_gate.py","run.sh","relay.py","guest_21770511.py","record_actor.c","native_input.c","archive.h","resource_view.h","passive_fields.h","phase_wire.h","menu_go.py","verify_menu.py"):
        s=(base/n).read_text(encoding="utf-8-sig").replace("21772101",str(seed)).replace("24433",str(port)).replace("branch-m1","branch-"+tag)
        if n=="verify_menu.py":
            s=s.replace(f"th07-ordinary-route-movement-{seed}/{seed}",f"th07-native-route-direction/accelerator/{seed}")
        if n=="guest_admin.py":
            s=s.replace("repo=work.parents[3]","repo=work.parents[4]")
        if n=="run.sh":
            s=s.replace("ad9126d9bbb4ed469cde911dd272b8dfa53e466996fcbdb6eea16e06dee23978",sha((o/"registration.json").read_bytes()))
        (case/n).write_text(s,newline="\n",encoding="utf8")
def names():return ["native_input.c","archive.h","phase_wire.h","passive_fields.h","resource_view.h","stock_gate.py","guest_21770511.py","relay.py","qmp.py","policy.py","run.sh","record_actor.c","reforward.py","route_contract.py"]
def launch(i):
    q=expect[i];seed,tag,port,case,o=scoped(i);assert (o/"registration.json").is_file()
    if (case/"vm.private.txt").exists():raise RuntimeError("Existing enrollment: preserve without rerun")
    clone(i)
    refs=(base/"vm.private.txt").read_text().strip();assert re.fullmatch(r"/var/tmp/toho-th07-branch-m1\.[A-Za-z0-9]{8}",refs)
    sources={n:sha((case/n).read_bytes()) for n in names()}
    dump(o/"execution-binding.json",dict(names=sources,policy=original["parent_sha256"],central_sha256=sha(cohort.read_bytes()),registration_sha256=sha((o/"registration.json").read_bytes())))
    path=remote("umask 077; test $(awk '/MemAvailable:/{print $2}' /proc/meminfo) -gt 7340032 && mktemp -d /var/tmp/toho-th07-branch-"+tag+".XXXXXXXX").decode().strip()
    assert re.fullmatch(r"/var/tmp/toho-th07-branch-"+tag+r"\.[A-Za-z0-9]{8}",path)
    (case/"vm.private.txt").write_text(path)
    payload=io.BytesIO()
    with tarfile.open(fileobj=payload,mode="w:gz") as z:
        for n in names():z.add(case/n,arcname=n)
        for n in ("registration.json","execution-binding.json"):z.add(o/n,arcname=n)
    remote("set -eu;umask 077;cd "+path+";mkdir focus;cd focus;tar xzf -;cc -O2 -pthread record_actor.c -ldl -lm -o original-actor; bash -n run.sh; ln "+refs+"/focus/parent.ts .; sha256sum original-actor parent.ts >binaries.sha256; test $(sha256sum original-actor|cut -d' ' -f1) = b608066f0c1e787a2263b5b77404ed011bdee6044adf10dd12e6f004cb9630b6",payload.getvalue())
    remote("set -eu;cd "+path+"; for f in noble-server-cloudimg-amd64.img native-v6.fs th07.iso immutable-media.sha256; do ln "+refs+"/\"$f\" \"$f\"; done; cat >start.sh; chmod 700 start.sh; ./start.sh",(case/"start.sh").read_bytes())
    subprocess.run([sys.executable,"-u",str(case/"menu_go.py")],check=True)
    pid=remote("set -eu;cd "+path+"/focus;cat >engineering-menu.json; nohup bash run.sh >controller.log 2>&1 </dev/null & echo $! >controller.pid;cat controller.pid",(o/"engineering-menu.json").read_bytes()).decode().strip()
    dump(o/"dispatch.json",dict(credit_id=seed,host="accelerator",controller_pid=int(pid),registration_sha256=sha((o/"registration.json").read_bytes()),menu_sha256=sha((o/"engineering-menu.json").read_bytes())))
    print("ACTUAL DISPATCH",seed,pid,flush=True)
    for _ in range(650):
        if remote("cd "+path+"/focus;test ! -e final-qmp.jsonl || echo paused").strip():break
        time.sleep(2)
    else:raise TimeoutError("Live original coordinator unresolved; preserve active case")
    if not remote("cd "+path+"/focus;test ! -s pivot.json || echo pivot").strip():
        data=remote("cd "+path+"/focus;tar czf - prefix prefix-policy.log controller.log final-qmp.jsonl original-start-utc disposition")
        (o/"no-anchor-source.tgz").write_bytes(data)
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            tr=[json.loads(z) for z in t.extractfile("prefix/decisions.ndjson").read().splitlines()]
            verdict=t.extractfile("disposition").read().decode().strip();last=tr[-1] if tr else {}
            raw=t.extractfile("prefix/raw.tgz").read(); native_match=None
            with tarfile.open(fileobj=io.BytesIO(raw)) as nf:
                nm={m.name.removeprefix("./"):m for m in nf.getmembers()}
                import numpy as np
                a=next((k for k in ("practice-record-prefix.bin","record-stage1.bin") if k in nm),None)
                if a:
                    tape=np.frombuffer(nf.extractfile(nm[a]).read()[44:],"<u2").reshape(-1,2)[:,0]; controls=[z for z in tr if "applied_mask" in z and z["tick"]+4<len(tape)]
                    native_match=[sum(bool(np.all(tape[z["tick"]+1:z["tick"]+5]==z["applied_mask"])) for z in controls),len(controls)]
        dump(o/"disposition.json",dict(credit_id=seed,role="TRAIN",anchored=False,eligible=False,gameover=last.get("kind")==2,source_disposition=verdict,prefix_action_windows_verified=native_match,last_observation=last,archive_sha256=sha(data),no_replacement=True));print("NO ANCHOR",seed,last.get("tick"),flush=True)
    else:
        collect(i,path)
def collect(i,path):
    seed,tag,port,case,o=scoped(i);reg=json.loads((o/"registration.json").read_bytes());remote_dir=path+"/focus"
    def cmd(s):return remote("cd "+remote_dir+" && "+s)
    cmd('export PYTHONPATH=$HOME/.local/share/toho-ml/distributed-ppo/venv/lib/python3.14/site-packages:/usr/lib/python3/dist-packages OMP_NUM_THREADS=1; taskset -c 26 $HOME/.local/share/toho-ml/distributed-ppo/venv/bin/python reforward.py >reforward.log 2>&1 || echo reforward-check-failed')
    namelist="registration.json execution-binding.json binaries.sha256 engineering-menu.json controller.log controller.pid original-start-utc final-qmp.jsonl pivot.json prior-gray.bin presample-rng.bin anchor-rgb.bin prefix saved.jsonl physical-arms"
    # Keep even incomplete physical arms and omitted reforward, with explicit receipts.
    file="archive-"+str(seed)+".tgz"
    cmd("tar czf "+file+" -- "+namelist+" "+" ".join(reg["branch_order"])+" *-policy.log $(test ! -f policy-reforward.json || echo policy-reforward.json) reforward.log")
    digest=cmd("sha256sum "+file).split()[0].decode()
    data=cmd("cat "+file);assert digest==sha(data)
    (o/"native-full-route.tgz").write_bytes(data)
    dump(o/"raw-closure.json",dict(credit_id=seed,role="TRAIN",archive_sha256=digest,archive_bytes=len(data),central_sha256=sha(cohort.read_bytes()),registration_sha256=sha((o/"registration.json").read_bytes()),native_evidence_pending_independent_checks=True))
    print("PHYSICAL SOURCE SEALED",seed,digest,flush=True)
if __name__=="__main__":preallocate()
