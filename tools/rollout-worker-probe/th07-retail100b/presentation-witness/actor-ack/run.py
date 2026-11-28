"""One original Game Start with continuous, passive, server-certified framebuffer reads."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

import_path = Path.cwd() / "work/th07-route-engineering"
sys.path.insert(0, str(import_path))
import launch_ordinary_shadow as native

HERE = Path(__file__).resolve().parent
STUDY = native.OUTPUT / "th07-ordinary-external-ack-21770614"
SEED = 21770614
HOST = "accelerator"
CAP = 120 * 1024**2
native.STUDY = STUDY
native.SCRATCH = HERE


def prepare():
    STUDY.mkdir(exist_ok=True)
    if (STUDY/"protocol.json").exists():
        raise FileExistsError("Original TRAIN case already registered")
    chosen = {key: HERE/key for key in ("render_fence", "ordinary_shadow.c", "fence.h")}
    target, assets, baseline = native.stage_host(HOST, chosen)
    native.write(STUDY/"remote.private.json", {HOST:target})
    lane = dict(seed=SEED,host=HOST,arm="parent",role="train",sha256=native.PARENT,native_rank=1,
                physical_cpu_ids=[10,12,14],budget_ms=1500,action_history="none",shadow_arm_tick=128)
    plan = dict(role="train",lanes=[lane],host_asset_sha256={HOST:assets},runtime_image={HOST:native.IMAGES[HOST]},
                checkpoint=native.PARENT,exact_legacy_driver_sha256={HOST:baseline},type="Passive continuous ordinary Game Start",
                initial_state="Normal Reimu A, two spare lives and three bombs. Zero continues.",
                measurement=dict(arm_tick=128,first_tick=132,last_tick="last playable Stage1 decision",step=4,raw_cap_bytes=CAP,
                        external_consumer="Immediately preceding model forward, actual legacy actor opens expected four-cell atomic ring inode for native tick t-1, reads entire 13944-byte packet, verifies header/word clocks, records digest and completion time. No wait or replacement. Independently match exact receipt and raw gray/HUD bytes against server and native logs. Only legacy input reaches actor.",
                        exact_consumer_smoke_sha256=native.sha(HERE/"smoke-result.json"),original_action_input="Legacy gray and absolute difference against preceding real camera only",
                        publication="XRecord order of original drawable MIT-SHM write and observer XGetImage, stable before/after native clock and original consumed/previous words, post-rename CLOCK_MONOTONIC certificate",
                        channels=["primary exact read-age one","one second physical read at native commit of the same write if needed; both reads match their gray and HUD bytes, server sequence unchanged","before-forward and before-command separately"],
                        timing=["immediately before legacy actor_forward invocation","immediately before sending legacy action"],
                        duplicate_read_age="Use latest ordinal with same verified observed read tick that was published before the specific deadline. Do not select by pixel agreement.",
                        semantics="Read age is stage tick at decision minus native stage tick during the entire physical read. Internal render or simulation age unobserved.",
                        reporting="Every eligible Stage1 decision from tick132 until actual terminal or verified Stage transition, all unavailable rows retained; earlier 132–2528 common interval analyzed separately.",
                        producer_limits="Max 22000 original display ordinals, 600s, 160000 X events, 48 MiB compact selected frame body, 120 MiB combined raw. Sealed per-read member offset and both original/corrected proof; if cap encountered record missing."))
    native.write(STUDY/"protocol.json",plan)
    print(native.sha(STUDY/"protocol.json"),flush=True)


def collect(digest):
    _,targets,plan=native.plan(digest)
    target=targets[HOST]
    raw=STUDY/"raw"
    raw.mkdir(exist_ok=True)
    p=raw/f"{SEED}-parent"
    for _ in range(90):
        native.sync(HOST,plan["lanes"],raw,digest,lambda _:{"target":target})
        if (p/"source-transfer.json").is_file():break
        time.sleep(6)
    else:raise TimeoutError("Ordinary physical original still running")
    route=f"{target}/record/{SEED}-parent/presentation-shadow"
    inventory=native.remote(HOST,f"cd '{route}' && find . -maxdepth 1 -type f -printf '%s %f\\n'")
    files={name:int(size) for size,name in (s.split() for s in inventory.splitlines())}
    if not all(re.fullmatch(r"[\w.\-]+", n) for n in files):raise ValueError("Unexpected source member")
    count=sum(files.values())+sum(f.stat().st_size for f in p.iterdir() if f.is_file())
    if count>=CAP or "ordinary-action-deadlines.json" not in files:raise ValueError(("Source limit or incomplete",count,files.keys()))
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


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","launch","collect"))
    parser.add_argument("digest",nargs="?")
    args=parser.parse_args()
    if args.action=="prepare":prepare()
    elif args.action=="launch":native.launch(args.digest,HOST)
    else:collect(args.digest)
