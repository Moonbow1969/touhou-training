"""Acquire two full original Normal TRAIN credits with passive contact timing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import subprocess
import time

from launch_focus_original import STUDY as FOCUS_PILOT
from launch_ordinary_shadow import CPUS, IMAGES, write
from launch_persistence_pairs import read, sha
from stage_movement_pairs import OUTPUT, PARENT, ROOT, SCRATCH, host_connection, remote, scope, stage_file
from watch_movement_original_sources import sync


STUDY=OUTPUT/"th07-ordinary-contact-train"
OBSERVER=ROOT/"work/th07-retail-census/hit-onset-1.00b"
SEEDS={"accelerator":(21770621,),"endeavor":(21770622,)}
EXPANSION={"accelerator":(21770623,21770624),"endeavor":(21770625,21770626)}
LOCAL_FILES=("sample_ordinary_contact.c","ordinary_contact_witness.py",
             "patch_ordinary_contact_worker.py","run_ordinary_contact_credit.py")


def headers():
    STUDY.mkdir()
    files={}
    for name in ("snapshot_exact.h","passive_onset.c"):
        old=OBSERVER/name
        text=old.read_text(encoding="utf-8")
        if name=="snapshot_exact.h":
            condition="s.stage!=1||(s.flags&11)!=1"
            if text.count(condition)!=1:
                raise ValueError("Pinned original mode predicate changed")
            text=text.replace(condition,"s.stage!=1||(s.flags&11)!=0")
        else:
            marker="a.stage!=1 || a.shot!=0 || a.continues"
            if text.count(marker)!=1:
                raise ValueError("Pinned original player sidecar changed")
            text=text.replace(marker,marker+" || a.retry")
        path=STUDY/name
        path.write_text(text,encoding="utf-8",newline="\n")
        files[name]=path
    return files


def stage(host, files):
    baseline=scope(read(FOCUS_PILOT/"remote.private.json")[host])
    old=read(FOCUS_PILOT/"protocol.json")["host_asset_sha256"][host]
    tool="record/tool"
    target=scope(remote(host,"umask 077 && mktemp -d /var/tmp/moonbow-th07-retail-100b-preflight/late-movement.XXXXXXXX"))
    remote(host,f"set -eu; cd {shlex.quote(target)}; umask 077; ln -s '{baseline}/input' input; "
                f"ln -s '{baseline}/tools' tools; mkdir -p record/policies; cp -a '{baseline}/{tool}' {tool}; "
                f"cp '{baseline}/record/policies/parent.ts' record/policies/")
    staged={**files,**{name:SCRATCH/name for name in LOCAL_FILES}}
    for name,path in staged.items():
        stage_file(host,path,f"{target}/{tool}/{name}")
    _,_,python=host_connection(host)
    smoke=shlex.quote("rc=0; /probe/ordinary-contact || rc=$?; test \"$rc\" = 2")
    assets=[f"{tool}/{name}" for name in (*staged,"ordinary-contact","play_record.py","start.sh")]
    result=remote(host,f"set -eu; cd '{target}'; "
                f"{python} {tool}/patch_ordinary_contact_worker.py {tool}/play_record.py {old[f'{tool}/play_record.py']}; "
                f"cc -O2 -std=c11 -static -o {tool}/ordinary-contact {tool}/sample_ordinary_contact.c; "
                f"docker run --rm --network none --entrypoint /bin/sh -v '{target}/{tool}:/probe:ro' {IMAGES[host]} "
                f"-c {smoke}; sha256sum {' '.join(assets)}")
    new={name:digest for digest,name in (line.split() for line in result.splitlines())}
    if set(new)!=set(assets) or any(new[f"{tool}/{n}"]!=sha(p) for n,p in staged.items()):
        raise ValueError("Original passive recorder differs from scoped source")
    return target,{**{n:v for n,v in old.items() if n!="record/policies/focus.ts"},**new}


def prepare(schedule):
    files=headers()
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs={host:workers.submit(stage,host,files) for host in schedule}
        result={host:job.result() for host,job in jobs.items()}
    write(STUDY/"remote.private.json",{host:r[0] for host,r in result.items()})
    plan=dict(role="train",type="Passive direct-player-state data for actual contact and miss supervision",
              actor_sha256=PARENT,host_asset_sha256={host:r[1] for host,r in result.items()},
              original_start=dict(rank=1,shot="Reimu A",spares=2,bombs=3,continues=0),
              method="Freeze original learned controls. Independently sample retail player state, native tick and current/previous consumed words, state fields twice bracketed by the native manager clock.",
              contact_label="Require controllable state 0 at t−1 and state 2 with replay event bit 0x2 at t. Resolve subsequent commitment and Bomb separately when native timing is witnessed.",
              training_future="Derive first-contact risk for actual camera histories. Preserve unknown intervals and keep TRAIN authors and original sources grouped.",
              observer_resource="Read-only 500-microsecond minimum polling interval, 40,000-row RAM cap and a 300-second bound.",
              exact_reader_inputs={name:sha(OBSERVER/name) for name in files},
              lanes=[dict(seed=seed,host=host,arm="parent",role="train",sha256=PARENT,native_rank=1,
                          physical_cpu_ids=CPUS[host],budget_ms=1500,action_history="none")
                     for host,seeds in schedule.items() for seed in seeds])
    path=STUDY/"protocol.json"
    write(path,plan)
    print(sha(path),flush=True)


def paths(expected):
    path=STUDY/"protocol.json"
    if sha(path)!=expected:
        raise ValueError("Frozen direct-contact roster changed")
    return path,read(path),{host:scope(p) for host,p in read(STUDY/"remote.private.json").items()}


def launch(expected,host):
    path,_,bindings=paths(expected)
    target=bindings[host]
    stage_file(host,path,f"{target}/record/protocol.json")
    _,_,python=host_connection(host)
    pid=remote(host,f"set -eu; cd '{target}'; test ! -e record/controller.pid; "
                      f"nohup {python} -u record/tool/run_ordinary_contact_credit.py '{expected}' '{host}' >record/controller.log 2>&1 </dev/null & "
                      "p=$!; printf '%s\\n' \"$p\" > record/controller.pid; cat record/controller.pid")
    print(host,pid,expected,flush=True)


def take_sidecar(host,target,folder,receipt):
    options,endpoint,_=host_connection(host)
    output=folder/"contact-observer"
    output.mkdir(exist_ok=True)
    for name,expected in receipt.items():
        if name not in ("original-contact.csv","original-contact-sensor.log","contact-sensor-exit.json"):
            raise ValueError("Unrecognized original telemetry artifact")
        path=output/name
        if not path.is_file():
            intermediate=path.with_suffix(path.suffix+".part")
            subprocess.run(["scp","-q",*options,f"{endpoint}:{target}/record/{folder.name}/contact-observer/{name}",
                            str(intermediate)],check=True,timeout=75)
            intermediate.replace(path)
        if sha(path)!=expected:
            raise ValueError("Original contact sidecar changed during transfer")
    write(output/"sidecar-transfer.json",receipt)


def collect(expected):
    _,plan,bindings=paths(expected)
    raw=STUDY/"raw"
    raw.mkdir(exist_ok=True)
    until=time.monotonic()+45*60
    while time.monotonic()<until:
        pending=0
        for lane in plan["lanes"]:
            host=lane["host"]
            binding=bindings[host]
            try:
                sync(host,[lane],raw,expected,lambda _:{"target":binding})
                folder=raw/f"{lane['seed']}-parent"
                if not (folder/"source-transfer.json").is_file():
                    pending+=1
                elif not (folder/"contact-observer/sidecar-transfer.json").is_file():
                    receipt=read(folder/"disposition.json")
                    take_sidecar(host,binding,folder,receipt["contact_sidecar_sha256"])
                    print(host,lane["seed"],receipt["status"],len(receipt["contact_sidecar_sha256"]),flush=True)
            except (OSError,subprocess.SubprocessError) as error:
                pending+=1
                print(host,"transfer retry",type(error).__name__,flush=True)
        if not pending:
            return
        time.sleep(8)
    raise TimeoutError("Registered original contact witness unfinished")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","launch","collect"))
    cli.add_argument("--host",choices=tuple(SEEDS))
    cli.add_argument("--expansion",action="store_true")
    cli.add_argument("--registration-sha256")
    args=cli.parse_args()
    if args.expansion:
        STUDY=OUTPUT/"th07-ordinary-contact-expansion"
    if args.action=="prepare":
        prepare(EXPANSION if args.expansion else SEEDS)
    elif args.action=="collect" and args.registration_sha256:
        collect(args.registration_sha256)
    elif args.action=="launch" and args.registration_sha256 and args.host:
        launch(args.registration_sha256,args.host)
    else:
        cli.error("Supply the exact registration and, for launch, the assigned host")
