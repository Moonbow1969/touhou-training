"""Acquire another on-policy original TRAIN generation from the protected update."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex

import launch_ordinary_contact as native
from launch_ordinary_shadow import write
from launch_persistence_pairs import read, sha
from stage_movement_pairs import OUTPUT, PARENT, host_connection, remote, scope, stage_file


SOURCE = OUTPUT / "th07-ordinary-contact-expansion"
STUDY = OUTPUT / "th07-contact-ppo-next-train"
FIT = OUTPUT / "th07-contact-timed-ppo-protected"
SEEDS = {"accelerator": (21770821, 21770822), "endeavor": (21770823, 21770824)}
CPUS = {"accelerator": [16, 18, 20], "endeavor": [10, 12, 14]}
SCALE_SEEDS = {"accelerator": tuple(range(21770851, 21770855)), "endeavor": tuple(range(21770855, 21770859))}
SCALE_CPUS = {"accelerator": [8, 17, 19], "endeavor": [1, 3, 5]}
CHILD_SEEDS = {"accelerator": tuple(range(21770861, 21770865)), "endeavor": tuple(range(21770865, 21770869))}
CHILD_CPUS = {"accelerator": [16, 18, 20], "endeavor": [10, 12, 14]}


def stage(host, model, expected, runner):
    settings = read(SOURCE / "protocol.json")["host_asset_sha256"][host]
    previous = scope(read(SOURCE / "remote.private.json")[host])
    new = scope(remote(host, "umask 077 && mktemp -d /var/tmp/moonbow-th07-retail-100b-preflight/late-movement.XXXXXXXX"))
    remote(host, f"set -eu; cd '{new}'; umask 077; ln -s '{previous}/input' input; "
           f"ln -s '{previous}/tools' tools; mkdir -p record/policies; cp -a '{previous}/record/tool' record/tool")
    model_rel, runner_rel = "record/policies/parent.ts", "record/tool/run_ordinary_contact_credit.py"
    stage_file(host, model, f"{new}/{model_rel}")
    stage_file(host, runner, f"{new}/{runner_rel}")
    _, _, python = host_connection(host)
    cpus = ",".join(map(str, CPUS[host]))
    preflight = shlex.quote("import os, torch; torch.set_num_threads(1); "
                           f"assert sorted(os.sched_getaffinity(0)) == {CPUS[host]}; "
                           "m=torch.jit.load('record/policies/parent.ts',map_location='cpu'); "
                           "assert [v.numel() for v in m(torch.zeros(1,2,112,96))]==[9,2,2,2,1]")
    report = remote(host, f"set -eu; cd '{new}'; taskset -c '{cpus}' {python} -c {preflight}; "
                    f"sha256sum '{model_rel}' '{runner_rel}'")
    assets = {name: digest for digest, name in (line.split() for line in report.splitlines())}
    if assets != {model_rel: expected, runner_rel: sha(runner)}:
        raise ValueError("Updated behavior export or scoped runner changed")
    return new, settings | assets


def prepare(scale_pilot=False, child=False):
    fit_dir = OUTPUT / "th07-contact-timed-ppo-generation-two" if child else FIT
    fit = read(fit_dir / "report.json")
    model = fit_dir / "contact.ts"
    expected = sha(model)
    behavior_parent = sha(FIT / "contact.ts") if child else PARENT
    if not fit["protected"] or fit["arms"]["contact"]["policy_sha256"] != expected or fit["parent_sha256"] != behavior_parent:
        raise ValueError("Expected the exact protected contact TRAIN fit")
    STUDY.mkdir()
    original_runner = Path(native.__file__).with_name("run_ordinary_contact_credit.py")
    template = original_runner.read_text(encoding="utf-8")
    guard = 'r["seed"] not in range(21770621,21770627)'
    if template.count(guard) != 1:
        raise ValueError("Original training dispatcher changed")
    runner = STUDY / original_runner.name
    selected = sorted(seed for lane in SEEDS.values() for seed in lane)
    expected_range = f'r["seed"] not in range({selected[0]},{selected[-1] + 1})'
    code = template.replace(guard, expected_range)
    if scale_pilot or child:
        count_guard = "len(lanes) not in (1,2)"
        if code.count(count_guard) != 1:
            raise ValueError("Previous training lane guard did not match")
        code = code.replace(count_guard, "len(lanes) != 4")
    runner.write_text(code, encoding="utf-8", newline="\n")
    compile(runner.read_text(encoding="utf-8"), str(runner), "exec")
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {host: pool.submit(stage, host, model, expected, runner) for host in SEEDS}
        staged = {host: task.result() for host, task in tasks.items()}
    write(STUDY / "remote.private.json", {host: target for host, (target, _) in staged.items()})
    inherited = read(SOURCE / "protocol.json")
    replace = {"actor_sha256", "host_asset_sha256", "lanes", "training_future"}
    plan = {key: value for key, value in inherited.items() if key not in replace}
    understanding = ("Eight new ordinary TRAIN credits from the second protected PPO, following its complete independent four-pair pilot. "
                     "This cohort is outside every held or generation-one training roster, and is intended for the next on-policy update."
                     if child else
                     "Eight fresh ordinary independent TRAIN credits reserved on separate physical cores while "
                     "both held cohorts run. The behavior is identical to the prior four-credit original training "
                     "roster. The key throughput audit compares actual game ticks/s and exact control at this "
                     "concurrency while preserving every technical disposition."
                     if scale_pilot else
                     "Four fresh on-policy originals for a follow-up PPO generation. Collected irrespective "
                     "of the separately registered held pilot. The arm filename parent denotes the frozen "
                     "behavior for this generation and its exact asset hash differs from the previous parent.")
    plan.update(actor_sha256=expected, parent_generation=behavior_parent, fit_sha256=sha(fit_dir / "report.json"),
                scale_pilot=scale_pilot, child_generation=child,
                host_asset_sha256={host: assets for host, (_, assets) in staged.items()},
                training_future=understanding,
                lanes=[dict(seed=seed, host=host, arm="parent", role="train", sha256=expected,
                            native_rank=1, physical_cpu_ids=CPUS[host], budget_ms=1500, action_history="none")
                       for host, seeds in SEEDS.items() for seed in seeds])
    write(STUDY / "protocol.json", plan)
    print(sha(STUDY / "protocol.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "launch", "collect"))
    cli.add_argument("--host", choices=tuple(SEEDS))
    cli.add_argument("--registration-sha256")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--scale-pilot", action="store_true")
    mode.add_argument("--child-rollouts", action="store_true")
    args = cli.parse_args()
    if args.scale_pilot:
        STUDY = OUTPUT / "th07-contact-ppo-train-scale-pilot"
        SEEDS, CPUS = SCALE_SEEDS, SCALE_CPUS
    if args.child_rollouts:
        STUDY = OUTPUT / "th07-contact-ppo-generation-three-train"
        SEEDS, CPUS = CHILD_SEEDS, CHILD_CPUS
    native.STUDY = STUDY
    if args.action == "prepare":
        prepare(args.scale_pilot, args.child_rollouts)
    elif args.action == "launch" and args.host and args.registration_sha256:
        native.launch(args.registration_sha256, args.host)
    elif args.action == "collect" and args.registration_sha256:
        native.collect(args.registration_sha256)
    else:
        cli.error("Supply a frozen registration and the assigned host when launching")
