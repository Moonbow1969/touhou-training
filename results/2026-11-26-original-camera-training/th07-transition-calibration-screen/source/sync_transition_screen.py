"""Fetch both immutable dispositions from the independent TRAIN mechanism screen."""

import json
import subprocess
import time

from launch_transition_screen import STUDY, read, sha
from stage_movement_pairs import host_connection, remote, scope


def sync():
    plan = read(STUDY / "protocol.json")
    paths = read(STUDY / "remote.private.json")
    out = STUDY / "raw"
    out.mkdir(exist_ok=True)
    deadline = time.monotonic() + 45 * 60
    for row in plan["lanes"]:
        host = row["host"]
        base = scope(paths[host])
        name = f"{row['seed']}-{row['arm']}"
        case = f"{base}/record/{name}"
        options, target, _ = host_connection(host)
        while True:
            signed = remote(host, f"if test -s '{case}/disposition.json'; then sha256sum '{case}/disposition.json' | cut -d ' ' -f1; fi")
            if signed:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No disposition sealed: {host}/{name}")
            time.sleep(12)
        stage = out / f".{name}.transfer"
        stage.mkdir(exist_ok=False)
        subprocess.run(["scp", "-q", "-r", *options, f"{target}:{case}", str(stage)], check=True, timeout=150)
        current = stage / name
        if sha(current / "disposition.json") != signed:
            raise ValueError(f"Original receipt changed during transfer: {name}")
        current.replace(out / name)
        stage.rmdir()
        print(json.dumps(dict(host=host, seed=row["seed"], disposition_sha256=signed)), flush=True)


if __name__ == "__main__":
    sync()
