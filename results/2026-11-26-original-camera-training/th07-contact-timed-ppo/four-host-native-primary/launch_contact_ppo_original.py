"""Run a held native TH07 sanity check of the protected update against its parent."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex

from launch_focus_original import start, transfer
import launch_focus_original as native
from launch_ordinary_shadow import CPUS, write
from launch_persistence_pairs import host_state, read, sha
from stage_movement_pairs import OUTPUT, PARENT, HOSTS, host_connection, remote, scope, stage_file


STUDY = OUTPUT / "th07-contact-ppo-original"
FIT = OUTPUT / "th07-contact-timed-ppo-protected"
SEEDS = {"accelerator": (21770811, 21770812), "endeavor": (21770813, 21770814)}
CONFIRMATION_SEEDS = {"accelerator": tuple(range(21770831, 21770835)), "endeavor": tuple(range(21770835, 21770839))}
NEXT_SEEDS = {"accelerator": (21770841, 21770842), "endeavor": (21770843, 21770844)}
NEXT_CPUS = {"accelerator": [16, 18, 20], "endeavor": [10, 12, 14]}
ROOT_EXPANDED_SEEDS = {"accelerator": (21770871, 21770872), "endeavor": (21770873, 21770874)}
THREE_HOST_SEEDS = {"accelerator": (21770875, 21770876), "endeavor": (21770877, 21770878)}
GENERATION_THREE_SEEDS = {"accelerator": (21770881, 21770882), "endeavor": (21770883, 21770884)}
FOUR_HOST_ROOT_SEEDS = {"accelerator": (21770891,), "endeavor": (21770892,)}
SCALE_CPUS = {"accelerator": [8, 17, 19], "endeavor": [1, 3, 5]}


def stage(host, paths, runner):
    previous = read(host_state(host))
    source = scope(previous["target"])
    target = scope(remote(host, "umask 077 && mktemp -d /var/tmp/moonbow-th07-retail-100b-preflight/late-movement.XXXXXXXX"))
    remote(host, f"set -eu; cd '{target}'; umask 077; ln -s '{source}/input' input; "
           f"ln -s '{source}/tools' tools; mkdir -p record/policies; cp -a '{source}/record/tool' record/tool")
    for arm, model in paths.items():
        stage_file(host, model, f"{target}/record/policies/{arm}.ts")
    runner_relative = "record/tool/run_ordinary_movement_pairs.py"
    if runner is not None:
        stage_file(host, runner, f"{target}/{runner_relative}")
    _, _, python = host_connection(host)
    check = shlex.quote("import torch; torch.set_num_threads(1); "
                        "x=torch.rand(8,2,112,96,generator=torch.Generator().manual_seed(708)); "
                        "a=torch.jit.load('record/policies/parent.ts',map_location='cpu')(x); "
                        "b=torch.jit.load('record/policies/contact.ts',map_location='cpu')(x); "
                        "assert [tuple(u.shape) for u in b]==[(8,9),(8,2),(8,2),(8,2),(8,1)]; "
                        "assert all(torch.isfinite(v).all() for v in b) and torch.equal(a[4],b[4]); "
                        "assert all(not torch.equal(u,v) for u,v in zip(a[:4],b[:4]))")
    paths = {f"record/policies/{arm}.ts": sha(model) for arm, model in paths.items()}
    if runner is not None:
        paths[runner_relative] = sha(runner)
    actual = remote(host, f"set -eu; cd '{target}'; {python} -c {check}; sha256sum {' '.join(paths)}")
    require = {name: digest for digest, name in (line.split() for line in actual.splitlines())}
    if require != paths:
        raise ValueError("Native policy bytes differ on host")
    return target, previous["assets"] | paths


def prepare(confirmation, generation_two, root_expanded, three_host, generation_three, four_host_root):
    root_actor = OUTPUT / "chained-six-game-ppo/policy/policy.ts"
    generation_one = FIT / "contact.ts"
    generation_two_fit = OUTPUT / "th07-contact-timed-ppo-generation-two"
    comparison = "original"
    if four_host_root:
        fit = OUTPUT / "th07-contact-timed-ppo-root-four-host"
        base = training_parent = root_actor
        roster, lanes_cpu, comparison = FOUR_HOST_ROOT_SEEDS, CPUS, "four-host-root-primary"
    elif generation_three:
        fit = OUTPUT / "th07-contact-timed-ppo-generation-three"
        base = training_parent = generation_two_fit / "contact.ts"
        roster, lanes_cpu, comparison = GENERATION_THREE_SEEDS, NEXT_CPUS, "third-generation"
    elif root_expanded:
        fit, base, training_parent = OUTPUT / "th07-contact-timed-ppo-root-expanded", root_actor, root_actor
        roster, lanes_cpu, comparison = ROOT_EXPANDED_SEEDS, CPUS, "expanded-root"
    elif three_host:
        fit = OUTPUT / "th07-contact-timed-ppo-generation-two-three-host"
        base, training_parent = generation_two_fit / "contact.ts", generation_one
        roster, lanes_cpu, comparison = THREE_HOST_SEEDS, SCALE_CPUS, "larger-gen2"
    elif generation_two:
        fit, base, training_parent = generation_two_fit, generation_one, generation_one
        roster, lanes_cpu, comparison = NEXT_SEEDS, NEXT_CPUS, "next-generation"
    else:
        fit, base, training_parent = FIT, root_actor, root_actor
        roster, lanes_cpu = (CONFIRMATION_SEEDS if confirmation else SEEDS), CPUS
    expected_base = sha(base)
    report = read(fit / "report.json")
    if not report["protected"] or report["parent_sha256"] != sha(training_parent) or report["between_arm_mean_tv_by_head"][-1] != 0:
        raise ValueError("The update does not preserve matched Bomb-protection semantics")
    if generation_two and not (report["original_decisions"] and len(report["sources"]) >= 3):
        raise ValueError("Incomplete ordinary on-policy fit")
    paths = {"parent": base, "contact": fit / "contact.ts"}
    hashes = {arm: sha(model) for arm, model in paths.items()}
    if hashes != {"parent": expected_base, "contact": report["arms"]["contact"]["policy_sha256"]}:
        raise ValueError("Original model identity differs from TRAIN report")
    runner = None
    STUDY.mkdir()
    if confirmation or four_host_root:
        old = Path(__file__).with_name("run_ordinary_movement_pairs.py")
        code = old.read_text(encoding="utf-8")
        guard = 'if len(rows) != 4 or {row["role"] for row in rows} != {"held"}:'
        if code.count(guard) != 1:
            raise ValueError("Cannot bind the independently prescribed native denominator")
        runner = STUDY / old.name
        count = 8 if confirmation else 2
        runner.write_text(code.replace(guard, guard.replace("!= 4", f"!= {count}"))
                          .replace("Expected two prospectively enrolled original pairs per rollout host",
                                   "Unexpected prospectively enrolled original pair count"),
                          encoding="utf-8", newline="\n")
        compile(runner.read_text(encoding="utf-8"), str(runner), "exec")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {host: pool.submit(stage, host, paths, runner) for host in roster}
        staged = {host: task.result() for host, task in futures.items()}
    write(STUDY / "remote.private.json", {host: path for host, (path, _) in staged.items()})
    lanes = [
        dict(seed=seed, arm=arm, host=host, role="held", physical_cpu_ids=lanes_cpu[host], budget_ms=1500,
             action_history="none", native_rank=1, sha256=hashes[arm])
        for host, seeds in roster.items() for i, seed in enumerate(seeds)
        for arm in (("parent", "contact") if (i + (host == "endeavor")) % 2 == 0 else ("contact", "parent"))
    ]
    plan = dict(role="held", study="Prospective original Normal comparison of two exact frozen actors",
                independent_confirmation=confirmation, generation=3 if generation_three else 2 if generation_two or three_host else 1,
                comparison=comparison,
                training_parent_sha256=sha(training_parent),
                train_report_sha256=sha(fit / "report.json"), models=hashes, lanes=lanes,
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
    phase = cli.add_mutually_exclusive_group()
    phase.add_argument("--confirmation", action="store_true")
    phase.add_argument("--generation-two", action="store_true")
    phase.add_argument("--root-expanded", action="store_true")
    phase.add_argument("--three-host", action="store_true")
    phase.add_argument("--generation-three", action="store_true")
    phase.add_argument("--four-host-root", action="store_true")
    args = cli.parse_args()
    if args.confirmation:
        STUDY = OUTPUT / "th07-contact-ppo-confirmation"
    if args.generation_two:
        STUDY = OUTPUT / "th07-contact-ppo-generation-two-original"
    if args.root_expanded:
        STUDY = OUTPUT / "th07-contact-ppo-root-expanded-original"
    if args.three_host:
        STUDY = OUTPUT / "th07-contact-ppo-three-host-original"
    if args.generation_three:
        STUDY = OUTPUT / "th07-contact-ppo-generation-three-original"
    if args.four_host_root:
        STUDY = OUTPUT / "th07-contact-ppo-four-host-native-primary"
    native.STUDY = STUDY
    native.PROTOCOL = STUDY / "protocol.json"
    if args.action == "prepare":
        prepare(args.confirmation, args.generation_two, args.root_expanded, args.three_host,
                args.generation_three, args.four_host_root)
    elif not args.registration_sha256:
        cli.error("Supply the frozen native protocol SHA")
    elif args.action == "transfer":
        transfer(args.registration_sha256)
    else:
        start(args.action, args.registration_sha256)
