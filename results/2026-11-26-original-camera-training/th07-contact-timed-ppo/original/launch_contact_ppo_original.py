"""Run a held native TH07 sanity check of the protected update against its parent."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import shlex

from launch_focus_original import start, transfer
import launch_focus_original as native
from launch_ordinary_shadow import CPUS, write
from launch_persistence_pairs import host_state, read, sha
from stage_movement_pairs import OUTPUT, PARENT, HOSTS, host_connection, remote, scope, stage_file


STUDY = OUTPUT / "th07-contact-ppo-original"
FIT = OUTPUT / "th07-contact-timed-ppo-protected"
SEEDS = {"accelerator": (21770811, 21770812), "endeavor": (21770813, 21770814)}


def stage(host, paths):
    previous = read(host_state(host))
    source = scope(previous["target"])
    target = scope(remote(host, "umask 077 && mktemp -d /var/tmp/moonbow-th07-retail-100b-preflight/late-movement.XXXXXXXX"))
    remote(host, f"set -eu; cd '{target}'; umask 077; ln -s '{source}/input' input; "
           f"ln -s '{source}/tools' tools; mkdir -p record/policies; cp -a '{source}/record/tool' record/tool")
    for arm, model in paths.items():
        stage_file(host, model, f"{target}/record/policies/{arm}.ts")
    _, _, python = host_connection(host)
    check = shlex.quote("import torch; torch.set_num_threads(1); "
                        "x=torch.rand(8,2,112,96,generator=torch.Generator().manual_seed(708)); "
                        "a=torch.jit.load('record/policies/parent.ts',map_location='cpu')(x); "
                        "b=torch.jit.load('record/policies/contact.ts',map_location='cpu')(x); "
                        "assert [tuple(u.shape) for u in b]==[(8,9),(8,2),(8,2),(8,2),(8,1)]; "
                        "assert all(torch.isfinite(v).all() for v in b) and torch.equal(a[4],b[4]); "
                        "assert all(not torch.equal(u,v) for u,v in zip(a[:4],b[:4]))")
    paths = {f"record/policies/{arm}.ts": sha(model) for arm, model in paths.items()}
    actual = remote(host, f"set -eu; cd '{target}'; {python} -c {check}; sha256sum {' '.join(paths)}")
    require = {name: digest for digest, name in (line.split() for line in actual.splitlines())}
    if require != paths:
        raise ValueError("Native policy bytes differ on host")
    return target, previous["assets"] | paths


def prepare():
    report = read(FIT / "report.json")
    if not report["protected"] or report["parent_sha256"] != PARENT or report["between_arm_mean_tv_by_head"][-1] != 0:
        raise ValueError("The update does not preserve matched Bomb-protection semantics")
    paths = {"parent": OUTPUT / "chained-six-game-ppo/policy/policy.ts", "contact": FIT / "contact.ts"}
    hashes = {arm: sha(model) for arm, model in paths.items()}
    if hashes != {"parent": PARENT, "contact": report["arms"]["contact"]["policy_sha256"]}:
        raise ValueError("Original model identity differs from TRAIN report")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {host: pool.submit(stage, host, paths) for host in SEEDS}
        staged = {host: task.result() for host, task in futures.items()}
    STUDY.mkdir()
    write(STUDY / "remote.private.json", {host: path for host, (path, _) in staged.items()})
    lanes = [
        dict(seed=seed, arm=arm, host=host, role="held", physical_cpu_ids=CPUS[host], budget_ms=1500,
             action_history="none", native_rank=1, sha256=hashes[arm])
        for host, seeds in SEEDS.items() for i, seed in enumerate(seeds)
        for arm in (("parent", "contact") if (i + (host == "endeavor")) % 2 == 0 else ("contact", "parent"))
    ]
    plan = dict(role="held", study="Can the complete protected PPO update outperform its exact behavior parent?",
                train_report_sha256=sha(FIT / "report.json"), models=hashes, lanes=lanes,
                host_asset_sha256={host: assets for host, (_, assets) in staged.items()},
                primary="Verified playable Stage 2 and original zero-Continue ending from ordinary Normal Game Start.",
                secondary="Native Stage 1 playable ticks, visible Letty, deaths, consumed Bombs and remaining stock.",
                control="Both actors sample all four heads using the same camera contract, without action overrides. "
                        "Pair actor seeds; original RNG is uncontrolled. Alternate order within and between hosts.",
                scope="Tests the entire protected update against its parent. Retiming-only was measured offline; "
                      "the two PPO timing policies were too similar for an informative four-pair native comparison.",
                exclusions="All enrolled outcomes are retained. Technical failures have a separate disposition and "
                           "missing arm results cannot enter paired analyses.")
    write(STUDY / "protocol.json", plan)
    print(sha(STUDY / "protocol.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "transfer", *HOSTS))
    cli.add_argument("--registration-sha256")
    args = cli.parse_args()
    native.STUDY = STUDY
    native.PROTOCOL = STUDY / "protocol.json"
    if args.action == "prepare":
        prepare()
    elif not args.registration_sha256:
        cli.error("Supply the frozen native protocol SHA")
    elif args.action == "transfer":
        transfer(args.registration_sha256)
    else:
        start(args.action, args.registration_sha256)
