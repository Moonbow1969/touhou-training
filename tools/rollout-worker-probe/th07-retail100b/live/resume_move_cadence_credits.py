"""Resume untouched registered games after a host resource gate interrupts cadence dispatch."""

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import time

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


def available_mib():
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    return int(next(line for line in meminfo if line.startswith("MemAvailable:")).split()[1]) // 1024


def resume(host, registration_sha):
    study = root / "record"
    path = study / "protocol.json"
    if sha(path) != registration_sha:
        raise ValueError("The registered protocol changed")
    plan = load(path)
    for name, expected in plan["host_asset_sha256"][host].items():
        if sha(root / name) != expected:
            raise ValueError(f"Registered host asset differs: {name}")
    rows = [row for row in plan["lanes"] if row["host"] == host]
    floor = plan["host_min_memory_mib"][host]
    with (
        (study / "cadence-resume.lock").open("x") as lock,
        (study / "cadence-resume.jsonl").open("x", encoding="utf-8", buffering=1) as ledger,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for row in rows:
            case = study / f"{row['seed']}-{row['arm']}"
            disposition = case / "disposition.json"
            if disposition.is_file():
                saved = load(disposition)
                if any(saved[k] != v for k, v in row.items()):
                    raise ValueError("An original disposition differs from enrollment")
                if saved["status"] == "ending-awaiting-original-verification":
                    break
                continue
            if case.exists():
                raise FileExistsError("An already started credit requires evidence review")
            deadline = time.monotonic() + 480
            while available_mib() < floor and time.monotonic() < deadline:
                time.sleep(5)
            if available_mib() < floor or shutil.disk_usage(study).free < plan["minimum_free_disk_gib"] * 1024**3:
                raise OSError("Host remains below the unmodified registered memory or disk floor")
            print(json.dumps(dict(row, event="dispatch", started=time.time(), mem_available_mib=available_mib())), file=ledger)
            result = run_credit(study, row)
            observer = case / "contact-observer"
            proof = {
                name: sha(observer / name)
                for name in ("original-contact.csv", "original-contact-sensor.log", "contact-sensor-exit.json")
                if (observer / name).is_file()
            }
            write(disposition, dict(result, contact_sidecar_sha256=proof))
            print(json.dumps(dict(row, event=result["status"], completed=time.time())), file=ledger)
            print(row["seed"], row["arm"], result["status"], flush=True)
            if result["status"] == "ending-awaiting-original-verification":
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("registration_sha")
    resume(**vars(parser.parse_args()))
