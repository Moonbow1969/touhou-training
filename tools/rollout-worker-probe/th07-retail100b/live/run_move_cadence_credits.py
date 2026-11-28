"""Execute the prospectively enrolled native cadence blocks on one physical host."""

import argparse
import json
from pathlib import Path
import shutil
import time

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


def run(host, registration_sha):
    study = root / "record"
    protocol = study / "protocol.json"
    if sha(protocol) != registration_sha:
        raise ValueError("The registered full-credit protocol changed")
    plan = load(protocol)
    rows = [row for row in plan["lanes"] if row["host"] == host]
    if not rows:
        raise ValueError("The host has no registered credits")
    for name, expected in plan["host_asset_sha256"][host].items():
        if sha(root / name) != expected:
            raise ValueError(f"Registered host asset differs: {name}")

    with (study / "cadence-dispatch.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
        for row in rows:
            seed, arm = row["seed"], row["arm"]
            if sha(study / "policies" / f"{arm}.ts") != plan["frozen_policy_sha256"]:
                raise ValueError("Cadence arms do not share the registered checkpoint")
            meminfo = (Path("/proc") / "meminfo").read_text().splitlines()
            memory_kib = int(next(line for line in meminfo if line.startswith("MemAvailable:")).split()[1])
            if memory_kib < plan["host_min_memory_mib"][host] * 1024:
                raise OSError("Available memory below the registered host floor")
            if shutil.disk_usage(study).free < plan["minimum_free_disk_gib"] * 1024**3:
                raise OSError("Available disk below the registered host floor")
            case = study / f"{seed}-{arm}"
            if case.exists():
                raise FileExistsError(case)
            print(json.dumps(dict(row, event="dispatch", started=time.time())), file=ledger)
            result = run_credit(study, row)
            sidecar = case / "contact-observer"
            proof = {
                name: sha(sidecar / name)
                for name in ("original-contact.csv", "original-contact-sensor.log", "contact-sensor-exit.json")
                if (sidecar / name).is_file()
            }
            write(case / "disposition.json", dict(result, contact_sidecar_sha256=proof))
            print(json.dumps(dict(row, event=result["status"], completed=time.time())), file=ledger)
            print(seed, arm, result["status"], flush=True)
            if result["status"] == "ending-awaiting-original-verification":
                break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("host")
    cli.add_argument("registration_sha")
    run(**vars(cli.parse_args()))
