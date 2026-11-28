"""Register, dispatch and collect one passive native TH07 camera witness."""

import argparse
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
SEED = 21770601
CASE = f"{SEED}-parent"
FILES = ("ordinary_shadow_observations.py", "patch_ordinary_shadow.py", "run_th07_shadow_credit.py")


def write(path, doc):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(doc, stream, indent=2, sort_keys=True)
        stream.write("\n")


def prepare(producer, executable):
    original = read(FOCUS_PILOT / "protocol.json")["host_asset_sha256"][HOST]
    baseline = scope(read(FOCUS_PILOT / "remote.private.json")[HOST])
    if original["record/policies/parent.ts"] != PARENT:
        raise ValueError("Wrong existing qualified original actor")
    chosen = {"render_fence":executable, **{name:producer/name for name in ("ordinary_shadow.c", "fence.h")}}
    before = {name:sha(path) for name,path in chosen.items()}
    STUDY.mkdir()
    target = scope(remote(HOST, "umask 077 && mktemp -d /var/tmp/moonbow-th07-retail-100b-preflight/late-movement.XXXXXXXX"))
    write(STUDY / "remote.private.json", {HOST:target})
    remote(HOST, f"set -eu; cd '{target}'; umask 077; ln -s '{baseline}/input' input; ln -s '{baseline}/tools' tools; "
                 f"mkdir -p record/policies; cp -a '{baseline}/record/tool' record/tool; "
                 f"cp '{baseline}/record/policies/parent.ts' record/policies/")
    for name, path in (*chosen.items(), *((name,SCRATCH/name) for name in FILES)):
        stage_file(HOST, path, f"{target}/record/tool/{name}")
    tool = "record/tool"
    _, _, python = host_connection(HOST)
    expected_driver = original[f"{tool}/play_record.py"]
    paths = (f"{tool}/render_fence", f"{tool}/ordinary_shadow.c", f"{tool}/fence.h", f"{tool}/play_record.py",
             f"{tool}/start.sh", *(f"{tool}/{name}" for name in FILES))
    image = "sha256:e9bb0cd2e582e8b6f841aff4c37f801c83e367cd3457d012f6c69aef0139a475"
    dependency_probe = shlex.quote(
        "set -eu; ldd /probe/render_fence > /tmp/linked; ! grep -F 'not found' /tmp/linked; "
        "rc=0; /probe/render_fence || rc=$?; test \"$rc\" = 1"
    )
    result = remote(HOST, f"set -eu; cd '{target}'; "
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
    lanes = [dict(seed=SEED, host=HOST, arm="parent", role="train", sha256=PARENT,
                  native_rank=1, physical_cpu_ids=[2,4,6], budget_ms=1500, action_history="none")]
    protocol = dict(role="train", type="Original ordinary parent passive camera measurement", lanes=lanes,
                    initial_state="Original TH07 retail Japanese Normal Reimu A, ordinary Game Start, 2 spares and 3 Bombs",
                    checkpoint=PARENT, host_asset_sha256={HOST:existing}, runtime_image=image,
                    exact_legacy_driver_sha256=expected_driver,
                    paired_shadow=dict(arm_tick=128, first_tick=132, last_tick=248, target_ordinal="native_tick-130",
                                       payload="Legacy 96x112 grayscale remains the only new observation used by the parent",
                                       verification="Retain all 30 enrolled time windows. Verify source clock, pre-action availability, original word and legacy camera bytes. No late substitute."),
                    purpose="One physical telemetry witness. Record ordinary mismatch, coverage and action timing, without selecting a policy.")
    write(STUDY / "protocol.json", protocol)
    print(sha(STUDY / "protocol.json"), flush=True)


def plan(expected):
    path = STUDY / "protocol.json"
    if sha(path) != expected:
        raise ValueError("The original witness registration changed")
    state = scope(read(STUDY / "remote.private.json")[HOST])
    return path, state, read(path)


def launch(expected):
    path, target, _ = plan(expected)
    stage_file(HOST, path, f"{target}/record/protocol.json")
    _, _, python = host_connection(HOST)
    pid = remote(HOST, f"set -eu; cd '{target}'; test ! -e record/controller.pid; "
                       f"nohup {python} -u record/tool/run_th07_shadow_credit.py '{expected}' >record/controller.log 2>&1 </dev/null & "
                       "p=$!; printf '%s\\n' \"$p\" > record/controller.pid; cat record/controller.pid")
    print(json.dumps(dict(host=HOST, pid=int(pid), registration_sha256=expected)), flush=True)


def shadow_files(target, local):
    relative = f"record/{CASE}/presentation-shadow"
    rows = remote(HOST, f"cd '{target}/{relative}' && find . -maxdepth 1 -type f -size -2500k -exec sha256sum {{}} +")
    files = {}
    for row in rows.splitlines():
        digest, name = row.split()
        clean = name.removeprefix("./")
        if not re.fullmatch(r"(?:slot-\d{3}\.(?:bin|published)|probe[_-][\w.-]+|[\w][\w.-]+\.(?:log|csv|json|tsv|native|ack|ready))", clean):
            raise ValueError(f"Unexpected original display file: {name}")
        files[clean] = digest
    if not {"ordinary-action-deadlines.json", "display-probe.log"} <= files.keys() or len(files) > 128:
        raise ValueError("Original display evidence is incomplete")
    options, endpoint, _ = host_connection(HOST)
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


def collect(expected):
    _, target, registration = plan(expected)
    raw = STUDY / "raw"
    raw.mkdir(exist_ok=True)
    deadline = time.monotonic() + 60 * 60
    while time.monotonic() < deadline:
        sync(HOST, registration["lanes"], raw, expected, lambda _:{"target":target})
        if (raw / CASE / "source-transfer.json").is_file():
            shadow_files(target, raw / CASE / "presentation-shadow")
            return
        time.sleep(7)
    raise TimeoutError("Original shadow witness did not seal")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "launch", "collect"))
    cli.add_argument("--producer", type=Path)
    cli.add_argument("--producer-binary", type=Path)
    cli.add_argument("--registration-sha256")
    args = cli.parse_args()
    if args.action == "prepare" and args.producer and args.producer_binary:
        prepare(args.producer, args.producer_binary)
    elif args.action == "launch" and args.registration_sha256:
        launch(args.registration_sha256)
    elif args.action == "collect" and args.registration_sha256:
        collect(args.registration_sha256)
    else:
        cli.error("Provide the producer or the exact prospective registration hash")
