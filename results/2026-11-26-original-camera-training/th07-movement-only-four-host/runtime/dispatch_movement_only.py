"""Run two registered full-credit Movement-only visual-history diagnostic pairs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import shlex
from pathlib import Path

from dispatch import D, W, build, host_connection, host_state, read, remote, scope, sha, stage_file, transport, write


STUDY = D / "th07-movement-only-history-original"
ACTORS = ("reference", "movement")
LANES = (
    ("accelerator", 21772111, (2, 4, 6), ACTORS),
    ("endeavor", 21772112, (4, 6, 8), ACTORS[::-1]),
)


def stage(lane, models):
    host, seed, cores, order = lane
    previous = read(host_state(host))
    original = scope(previous["target"])
    destination = scope(remote(host, "umask 077 && mktemp -d /var/tmp/moonbow-th07-retail-100b-preflight/late-movement.XXXXXXXX"))
    remote(host, f"set -eu; cd '{destination}'; ln -s '{original}/input' input; ln -s '{original}/tools' tools; "
                 f"mkdir -p record/policies; cp -a '{original}/record/tool' record/tool; "
                 f"cp '{original}/record/policies/parent.ts' record/policies/parent.ts")

    worker = STUDY / f"{host}-play-record.py"
    build(host, W / f"{host}-play_record.py", worker)
    runner = STUDY / f"{host}-pair-runner.py"
    runner_source = W / f"{host}-run_ordinary_movement_pairs.py"
    assert sha(runner_source) == previous["assets"]["record/tool/run_ordinary_movement_pairs.py"]
    text = runner_source.read_text(encoding="utf-8")
    guard = 'if len(rows) != 4 or {row["role"] for row in rows} != {"held"}:'
    assert text.count(guard) == 1
    replacement = (f'if len(rows) != 2 or [row["arm"] for row in rows] != {list(order)!r} or '
                   f'{{row["seed"] for row in rows}} != {{{seed}}} or {{row["role"] for row in rows}} != {{"train"}}:')
    runner.write_text(text.replace(guard, replacement), encoding="utf-8", newline="\n")
    staged = {"record/tool/play_record.py": worker, "record/tool/visual_history.py": W / "visual_history.py",
              "record/tool/run_ordinary_movement_pairs.py": runner}
    staged.update({f"record/policies/{arm}.ts": file for arm, file in models.items()})
    for target, file in staged.items():
        stage_file(host, file, f"{destination}/{target}")
    digests = previous["assets"] | {target: sha(file) for target, file in staged.items()}

    sample = """import torch
torch.set_num_threads(1)
rng=torch.Generator().manual_seed(21772110)
cam=torch.rand(1,2,112,96,generator=rng)
past=torch.rand(1,3,128,generator=rng)
mask=torch.tensor([[True, False, True]])
load=lambda name: torch.jit.load('record/policies/'+name+'.ts',map_location='cpu').eval()
parent=load('parent')(cam)
reference, candidate=[load(arm)(cam,past,mask) for arm in ('reference','movement')]
assert [tuple(v.shape) for v in reference]==[(1,9),(1,2),(1,2),(1,2),(1,1),(1,128)]
assert all(torch.equal(reference[k],parent[k]) for k in range(5))
assert all(torch.equal(candidate[k],reference[k]) for k in range(1,6))
assert not torch.equal(candidate[0],reference[0])
"""
    cpu = ",".join(map(str, cores))
    _, _, python = host_connection(host)
    checked = remote(host, f"set -eu; cd '{destination}'; taskset -c {cpu} {python} -c {shlex.quote(sample)}; "
                            f"sha256sum {' '.join(digests)}")
    assert {name: h for h, name in (line.split() for line in checked.splitlines())} == digests
    return host, destination, digests


def prepare(models, digests):
    STUDY.mkdir(exist_ok=False)
    with ThreadPoolExecutor(2) as pool:
        hosts = list(pool.map(lambda lane: stage(lane, models), LANES))
    write(STUDY / "staged.private.json", dict(models=digests,
          remote={host: path for host, path, _ in hosts}, assets={host: bound for host, _, bound in hosts}))
    print("STAGED", sorted(host for host, _, _ in hosts), digests, flush=True)


def run(shadow, digests):
    staged = read(STUDY / "staged.private.json")
    assert staged["models"] == digests
    write(STUDY / "remote.private.json", staged["remote"])
    write(STUDY / "protocol.json", dict(
        role="train", purpose="Two original whole-credit diagnostic pairs isolating the frozen temporal Movement head",
        actors=digests, shadow_report_sha256=sha(shadow), source_sha256=sha(Path(__file__)),
        host_asset_sha256=staged["assets"],
        exact_cache_native_ticks=[4, 12, 24], initial_resources=[2, 3], continues=0,
        endpoint="Native Game Over or verified original ending. The original game RNG is uncontrolled.",
        interpretation="Focus, Shoot, Bomb and value share the original reference outputs on the same pixels. "
                       "The compared policies consume the same exact-age history protocol. No replacement starts.",
        lanes=[dict(seed=seed, host=host, role="train", arm=arm, sha256=digests[arm], budget_ms=1500,
                    action_history="none", visual_history="exact-native-ticks", physical_cpu_ids=cpu, native_rank=1)
               for host, seed, cpu, order in LANES for arm in order]))
    transport.STUDY, transport.PROTOCOL = STUDY, STUDY / "protocol.json"
    binding = sha(transport.PROTOCOL)
    print("BINDING", binding, flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda lane: transport.start(lane[0], binding), LANES))
    transport.transfer(binding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("reference", type=Path)
    parser.add_argument("movement", type=Path)
    parser.add_argument("--shadow", type=Path)
    args = parser.parse_args()
    models = {arm: getattr(args, arm) for arm in ACTORS}
    digests = {arm: sha(file) for arm, file in models.items()}
    assert len(set(digests.values())) == len(ACTORS)
    if args.action == "prepare":
        prepare(models, digests)
    else:
        if not args.shadow or not args.shadow.is_file():
            parser.error("The completed paired original-camera shadow report is required")
        run(args.shadow, digests)


if __name__ == "__main__":
    main()
