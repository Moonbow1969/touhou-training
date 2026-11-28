"""Run one independently registered, read-only projectile calibration credit."""

import argparse
from pathlib import Path
import shutil

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


def run(digest):
    study = root / "record"
    protocol = study / "protocol.json"
    if sha(protocol) != digest:
        raise ValueError("Projectile calibration registration changed")
    plan = load(protocol)
    lane, = plan["lanes"]
    if lane["seed"] != 21772221 or lane["role"] != "train" or lane["arm"] != "parent":
        raise ValueError("Unexpected original calibration assignment")
    for name, expected in plan["host_asset_sha256"].items():
        if sha(root / name) != expected:
            raise ValueError(f"Enrolled projectile runtime changed: {name}")
    mem = Path("/proc/meminfo").read_text().splitlines()
    available = int(next(x for x in mem if x.startswith("MemAvailable:")).split()[1])
    if available < 8 * 1024**2 or shutil.disk_usage(study).free < 8 * 1024**3:
        raise OSError("Accelerator has insufficient isolated full-credit headroom")
    case = study / f"{lane['seed']}-{lane['arm']}"
    if case.exists():
        raise FileExistsError("The sampled original was already started")
    (study / "calibration-started").open("x").close()
    result = run_credit(study, lane)
    sidecar = case / "projectile-sidecar.bin"
    write(case / "disposition.json", dict(result, projectile_sidecar_sha256=sha(sidecar) if sidecar.is_file() else None))
    print(lane["seed"], result["status"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("digest")
    run(**vars(cli.parse_args()))
