"""Register, dispatch and collect one passive native TH07 camera witness."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import time

from launch_focus_original import STUDY as FOCUS_PILOT
from launch_persistence_pairs import read, sha
from stage_movement_pairs import OUTPUT, PARENT, SCRATCH, host_connection, remote, scope, stage_file
from watch_movement_original_sources import sync


STUDY = OUTPUT / "th07-ordinary-shadow-21770601"
HOST = "accelerator"
CASE = "21770601-parent"
WAVE = {
    "accelerator": ((21770602,128), (21770603,2196), (21770604,4196)),
    "endeavor": ((21770605,4196), (21770606,2196), (21770607,128)),
}
FOLLOWUP = {"accelerator": ((21770608,4196),(21770609,2196)),
            "endeavor": ((21770610,2196),(21770611,4196))}
CPUS = {"accelerator": [2,4,6], "endeavor": [4,6,8]}
IMAGES = {
    "accelerator": "sha256:e9bb0cd2e582e8b6f841aff4c37f801c83e367cd3457d012f6c69aef0139a475",
    "endeavor": "sha256:b96760a85e8db7c860d1293f733694b0072c3d65b35e3fdb40cb711ed6d5a33e",
}
FILES = ("ordinary_shadow_observations.py", "patch_ordinary_shadow.py", "run_th07_shadow_credit.py")


def write(path, doc):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(doc, stream, indent=2, sort_keys=True)
        stream.write("\n")


def stage_host(host, chosen):
    original = read(FOCUS_PILOT / "protocol.json")["host_asset_sha256"][host]
    baseline = scope(read(FOCUS_PILOT / "remote.private.json")[host])
    if original["record/policies/parent.ts"] != PARENT:
        raise ValueError("Wrong existing qualified original actor")
    before = {name:sha(path) for name,path in chosen.items()}
    target = scope(remote(host, "umask 077 && mktemp -d /var/tmp/moonbow-th07-retail-100b-preflight/late-movement.XXXXXXXX"))
    remote(host, f"set -eu; cd '{target}'; umask 077; ln -s '{baseline}/input' input; ln -s '{baseline}/tools' tools; "
                 f"mkdir -p record/policies; cp -a '{baseline}/record/tool' record/tool; "
                 f"cp '{baseline}/record/policies/parent.ts' record/policies/")
    for name, path in (*chosen.items(), *((name,SCRATCH/name) for name in FILES)):
        stage_file(host, path, f"{target}/record/tool/{name}")
    tool = "record/tool"
    _, _, python = host_connection(host)
    expected_driver = original[f"{tool}/play_record.py"]
    paths = (f"{tool}/render_fence", f"{tool}/ordinary_shadow.c", f"{tool}/fence.h", f"{tool}/play_record.py",
             f"{tool}/start.sh", *(f"{tool}/{name}" for name in FILES))
    image = IMAGES[host]
    dependency_probe = shlex.quote(
        "set -eu; ldd /probe/render_fence > /tmp/linked; ! grep -F 'not found' /tmp/linked; "
        "rc=0; /probe/render_fence || rc=$?; test \"$rc\" = 1"
    )
    result = remote(host, f"set -eu; cd '{target}'; "
                          f"{python} {tool}/patch_ordinary_shadow.py {tool}/play_record.py {expected_driver}; "
                          f"chmod 755 {tool}/render_fence; "
                          f"docker run --rm --network none --entrypoint /bin/sh -v '{target}/{tool}:/probe:ro' {image} "
                          f"-c {dependency_probe}; "
                          f"sha256sum {' '.join(paths)}")
    assets = {name:digest for digest,name in (line.split() for line in result.splitlines())}
    if set(assets) != set(paths) or any(assets[f"{tool}/{name}"] != digest for name,digest in before.items()):
        raise ValueError("Passive display instrumentation changed on the real lane")
    existing = {k:v for k,v in original.items() if k != "record/policies/focus.ts"}
    existing.update(assets)
    return target, existing, expected_driver


def prepare(producer, executable, wave, followup):
    chosen = {"render_fence":executable, **{name:producer/name for name in ("ordinary_shadow.c", "fence.h")}}
    schedule = FOLLOWUP if followup else WAVE if wave else {HOST:((21770601,128),)}
    STUDY.mkdir()
    with ThreadPoolExecutor(max_workers=len(schedule)) as jobs:
        pending = {host:jobs.submit(stage_host,host,chosen) for host in schedule}
        staged = {host:result.result() for host,result in pending.items()}
    write(STUDY / "remote.private.json", {host:info[0] for host,info in staged.items()})
    lanes = [dict(seed=seed, host=host, arm="parent", role="train", sha256=PARENT, native_rank=1,
                  physical_cpu_ids=CPUS[host], budget_ms=1500, action_history="none", shadow_arm_tick=tick)
             for host,ranges in schedule.items() for seed,tick in ranges]
    protocol = dict(role="train", type="Original ordinary parent passive camera measurement", lanes=lanes,
                    initial_state="Original TH07 retail Japanese Normal Reimu A, ordinary Game Start, 2 spares and 3 Bombs",
                    checkpoint=PARENT, host_asset_sha256={host:v[1] for host,v in staged.items()},
                    runtime_image={host:IMAGES[host] for host in schedule},
                    exact_legacy_driver_sha256={host:v[2] for host,v in staged.items()},
                    paired_shadow=dict(first_tick="arm_tick+4", last_tick="arm_tick+120",
                                       target_ordinal="native_tick-(arm_tick+2)",
                                       payload="Legacy 96x112 grayscale remains the only new observation used by the parent",
                                       verification="Retain all 30 enrolled time windows. Verify source clock, pre-action availability, original word and legacy camera bytes. No late substitute."),
                    paired_analysis=dict(
                        selection=("Four independently initialized new Game Starts. Mirrored orders cover the two clocks with missing data in the first wave."
                                   if followup else "Six independent original credits, with mirrored time order."),
                        inference="Pool decisions only for descriptive estimates. Resample whole credits within host, never independent ticks.",
                        effect="Exact joint action total variation on gray and causal t−4 difference, plus skipped originally enrolled decisions and unknown bounds.",
                        adverse_window="Secondary diagnostic: decisions 1–120 original ticks before a directly witnessed contact associated with the 15-tick committed miss. Report independent credit support.",
                        test_native="Require point mean joint TV at least 0.03 with source-clustered lower 95% bound at least 0.01, or a predeclared high-risk decision effect of at least 0.05. Show missing-decision sensitivity.",
                        conclusion_low="Treat capture timing as low priority for this parent only if upper overall 95% bound is below 0.01 and the independently scored upper high-risk effect below 0.02.",
                    ) if wave or followup else None,
                    purpose="One physical telemetry witness. Record ordinary mismatch, coverage and action timing, without selecting a policy.")
    write(STUDY / "protocol.json", protocol)
    print(sha(STUDY / "protocol.json"), flush=True)


def plan(expected):
    path = STUDY / "protocol.json"
    if sha(path) != expected:
        raise ValueError("The original witness registration changed")
    state = {host:scope(target) for host,target in read(STUDY / "remote.private.json").items()}
    return path, state, read(path)


def launch(expected, host):
    path, targets, _ = plan(expected)
    target = targets[host]
    stage_file(host, path, f"{target}/record/protocol.json")
    _, _, python = host_connection(host)
    pid = remote(host, f"set -eu; cd '{target}'; test ! -e record/controller.pid; "
                       f"nohup {python} -u record/tool/run_th07_shadow_credit.py '{expected}' '{host}' >record/controller.log 2>&1 </dev/null & "
                       "p=$!; printf '%s\\n' \"$p\" > record/controller.pid; cat record/controller.pid")
    print(json.dumps(dict(host=host, pid=int(pid), registration_sha256=expected)), flush=True)


def shadow_files(host, target, case, local):
    relative = f"record/{case}/presentation-shadow"
    rows = remote(host, f"cd '{target}/{relative}' && find . -maxdepth 1 -type f -size -2500k -exec sha256sum {{}} +")
    files = {}
    for row in rows.splitlines():
        digest, name = row.split()
        clean = name.removeprefix("./")
        if not re.fullmatch(r"(?:slot-\d{3}\.(?:bin|published)|probe[_-][\w.-]+|[\w][\w.-]+\.(?:log|csv|json|tsv|native|ack|ready))", clean):
            raise ValueError(f"Unexpected original display file: {name}")
        files[clean] = digest
    if "ordinary-action-deadlines.json" not in files or len(files) > 128:
        raise ValueError("Original display evidence is incomplete")
    options, endpoint, _ = host_connection(host)
    args = " ".join(shlex.quote(name) for name in files)
    body = subprocess.check_output(["ssh", *options, endpoint,
                                    f"cd '{target}/{relative}' && tar -czf - -- {args}"], timeout=80)
    if len(body) > 8*1024**2:
        raise ValueError("Original short display trace exceeded its bound")
    local.mkdir()
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tar:
        names = tar.getmembers()
        if {entry.name for entry in names} != files.keys() or any(not entry.isfile() or entry.size > 2500*1024 for entry in names):
            raise ValueError("Unexpected closed display artifact inventory")
        for entry in names:
            with (local / entry.name).open("xb") as stream:
                stream.write(tar.extractfile(entry).read())
            if sha(local / entry.name) != files[entry.name]:
                raise ValueError("Original display data differs from the host")
    write(local / "shadow-source-hashes.json", files)


def sync_host(host, target, lanes, raw, expected):
    sync(host, lanes, raw, expected, lambda _:{"target":target})
    pending = 0
    for lane in lanes:
        case = f"{lane['seed']}-{lane['arm']}"
        folder = raw/case
        if not (folder/"source-transfer.json").is_file():
            pending += 1
        elif not (folder/"presentation-shadow/shadow-source-hashes.json").is_file():
            result = read(folder/"disposition.json")
            if result["shadow_deadlines_sha256"] is not None:
                shadow_files(host,target,case,folder/"presentation-shadow")
            print(host, case, result["status"], flush=True)
    return pending


def collect(expected):
    _, targets, registration = plan(expected)
    raw = STUDY / "raw"
    raw.mkdir(exist_ok=True)
    deadline = time.monotonic() + 60 * 60
    while time.monotonic() < deadline:
        with ThreadPoolExecutor(max_workers=len(targets)) as jobs:
            results = {
                host:jobs.submit(sync_host,host,target,[r for r in registration["lanes"] if r["host"]==host],raw,expected)
                for host,target in targets.items()
            }
            pending = 0
            for host, task in results.items():
                try:
                    pending += task.result()
                except (OSError, subprocess.SubprocessError) as error:
                    print(host, "transport retry", type(error).__name__, flush=True)
                    pending += 1
            if not pending:
                return
        time.sleep(7)
    raise TimeoutError("Original shadow witness did not seal")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "launch", "collect"))
    cli.add_argument("--producer", type=Path)
    cli.add_argument("--producer-binary", type=Path)
    cli.add_argument("--registration-sha256")
    rosters = cli.add_mutually_exclusive_group()
    rosters.add_argument("--wave", action="store_true")
    rosters.add_argument("--followup", action="store_true")
    cli.add_argument("--host", default=HOST, choices=tuple(WAVE))
    args = cli.parse_args()
    if args.followup:
        STUDY = OUTPUT / "th07-ordinary-shadow-followup"
    elif args.wave:
        STUDY = OUTPUT / "th07-ordinary-shadow-phase-wave"
    if args.action == "prepare" and args.producer and args.producer_binary:
        prepare(args.producer, args.producer_binary, args.wave,args.followup)
    elif args.action == "launch" and args.registration_sha256:
        launch(args.registration_sha256,args.host)
    elif args.action == "collect" and args.registration_sha256:
        collect(args.registration_sha256)
    else:
        cli.error("Provide the producer or the exact prospective registration hash")
