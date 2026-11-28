"""Stage and run the prospectively registered single-Focus native comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import shlex
import subprocess
import time

from launch_persistence_pairs import host_state, read, sha
from stage_movement_pairs import HOSTS, OUTPUT, PARENT, host_connection, remote, scope, stage_file
from watch_movement_original_sources import sync


FIT = OUTPUT / "th07-focus-only-sft-eight"
STUDY = OUTPUT / "th07-focus-only-original"
PROTOCOL = STUDY / "protocol.json"
LANES = {"accelerator": ((21770001, 21770002), [2, 4, 6]),
         "endeavor": ((21770003, 21770004), [4, 6, 8])}


def prepare():
    fit = read(FIT / "fit.json")
    if fit["protocol"]["parent_sha256"] != PARENT or not fit["eligible_for_native_visual_pilot"]:
        raise ValueError("Focus-only visual fit did not pass the frozen TRAIN diagnostic gate")
    artifacts = {"parent": OUTPUT / "chained-six-game-ppo/policy/policy.ts", "focus": FIT / "focus-visual.ts"}
    hashes = {arm: sha(path) for arm, path in artifacts.items()}
    if hashes != {"parent": PARENT, "focus": fit["fitted"]["focus-visual"]["export"]["sha256"]}:
        raise ValueError("Focus actor has changed after its TRAIN report")
    STUDY.mkdir()
    assets, binding, lanes = {}, {}, []
    for host, (seeds, cpus) in LANES.items():
        parent = read(host_state(host))
        source = scope(parent["target"])
        work = scope(remote(host, "umask 077 && mktemp -d /var/tmp/moonbow-th07-retail-100b-preflight/late-movement.XXXXXXXX"))
        remote(host, f"set -eu; cd '{work}'; umask 077; ln -s '{source}/input' input; ln -s '{source}/tools' tools; "
                     f"mkdir -p record/policies; cp -a '{source}/record/tool' record/tool")
        for arm, artifact in artifacts.items():
            stage_file(host, artifact, f"{work}/record/policies/{arm}.ts")
        _, _, python = host_connection(host)
        probe = shlex.quote("import torch; torch.set_num_threads(1); g=torch.Generator().manual_seed(771); "
                            "x=torch.rand(21,2,112,96,generator=g); "
                            "a=torch.jit.load('record/policies/parent.ts',map_location='cpu')(x); "
                            "b=torch.jit.load('record/policies/focus.ts',map_location='cpu')(x); "
                            "assert all(torch.equal(a[i],b[i]) for i in (0,2,3,4)); "
                            "assert torch.equal(a[1][:,0],b[1][:,0]); assert not torch.equal(a[1][:,1],b[1][:,1])")
        remote(host, f"set -eu; cd '{work}'; {python} -c {probe}")
        expected = dict(parent["assets"], **{"record/policies/focus.ts": hashes["focus"]})
        assets[host], binding[host] = expected, work
        for i, seed in enumerate(seeds):
            order = ("focus", "parent") if (i + (host == "endeavor")) % 2 else ("parent", "focus")
            for arm in order:
                lanes.append(dict(seed=seed, arm=arm, role="held", sha256=hashes[arm], native_rank=1,
                                  host=host, physical_cpu_ids=cpus, budget_ms=1500, action_history="none",
                                  focus_ablation=True))
    plan = dict(role="held", study="Original TH07 Normal Game Start parent versus visual Focus-only SFT residual",
                parent_sha256=PARENT, focus_fit_sha256=sha(FIT / "fit.json"),
                original_rank=1, starting_spares=2, starting_bombs=3, continues=0,
                primary="Actual playable Stage 2 or full official ending, as observed in the original.",
                secondary="Stage 1 ticks, entry to Letty, all native deaths, first loss, terminal stock and actual Bomb units.",
                manipulation="Actual Focus rate and consumed movement, with Stage 1 ticks 0–1999 reported separately.",
                followup_gate=dict(
                    meaning="Proceed to an independent eight-pair confirmation only after four exact pairs.",
                    early_focus_max=0.10, focus_after_visible_letty_min=0.50,
                    letty_arrivals="At least as many as the matched parent.",
                    stage_one_deaths_per_tick_ratio_max=0.90,
                    scope="A lower Focus rate can change how the frozen movement head behaves in the game.",
                ),
                control="Two native Game Starts per arm per host. Same actor seed within pair, independent original game RNG. "
                        "No action history, geometry correction, automatic Bomb, or scripted gameplay inputs.",
                intake="Preserve every enrolled outcome. Assess native endpoint separately from exact input-clock qualification.",
                interpretation="A pilot. No promotion without independent original confirmation.",
                host_asset_sha256=assets, lanes=lanes)
    (STUDY / "remote.private.json").write_text(json.dumps(binding, indent=2), encoding="utf-8")
    with PROTOCOL.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(plan, indent=2) + "\n")
    print(sha(PROTOCOL), flush=True)


def start(host, expected):
    if sha(PROTOCOL) != expected:
        raise ValueError("Unexpected frozen Focus-only native roster")
    path = scope(read(STUDY / "remote.private.json")[host])
    stage_file(host, PROTOCOL, path + "/record/protocol.json")
    _, _, python = host_connection(host)
    pid = remote(host, f"set -eu; cd '{path}'; test ! -f record/controller.pid; "
                       f"test \"$(sha256sum record/protocol.json | cut -d ' ' -f1)\" = '{expected}'; "
                       f"nohup {python} -u record/tool/run_ordinary_movement_pairs.py '{host}' > record/controller.log 2>&1 </dev/null & "
                       "p=$!; printf '%s\\n' \"$p\" > record/controller.pid; cat record/controller.pid")
    print(json.dumps(dict(host=host, pid=int(pid), registration_sha256=expected)), flush=True)


def transfer(expected):
    if sha(PROTOCOL) != expected:
        raise ValueError("Unexpected frozen Focus-only native roster")
    plan = read(PROTOCOL)
    binding = read(STUDY / "remote.private.json")
    raw = STUDY / "raw"
    raw.mkdir(exist_ok=True)
    start_time = time.monotonic()
    while time.monotonic() - start_time < 4 * 60 * 60:
        with ThreadPoolExecutor(max_workers=2) as workers:
            transfers = {host: workers.submit(sync, host, [lane for lane in plan["lanes"] if lane["host"] == host],
                                              raw, expected, lambda name: {"target": binding[name]}) for host in HOSTS}
            for host, result in transfers.items():
                try:
                    for changed in result.result():
                        print(json.dumps(dict(host=host, transferred=changed)), flush=True)
                except (OSError, subprocess.SubprocessError) as error:
                    print(json.dumps(dict(host=host, transfer_retry=type(error).__name__)), flush=True)
        if all((raw / f"{lane['seed']}-{lane['arm']}" / "source-transfer.json").is_file() for lane in plan["lanes"]):
            return
        time.sleep(7)
    raise TimeoutError("Focus-only native roster is incomplete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "transfer", *HOSTS))
    cli.add_argument("--registration-sha256")
    opts = cli.parse_args()
    if opts.action == "prepare":
        prepare()
    elif opts.registration_sha256 is None:
        cli.error("Provide the exact prospective roster SHA")
    elif opts.action == "transfer":
        transfer(opts.registration_sha256)
    else:
        start(opts.action, opts.registration_sha256)
