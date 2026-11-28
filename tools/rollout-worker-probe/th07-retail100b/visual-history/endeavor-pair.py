"""Run matched TH07 retail Normal Game Starts using the qualified native recorder."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from boot import boot, root
from post import post
from verify_record import verify


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.with_suffix(".pending").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2) + "\n")
    path.with_suffix(".pending").replace(path)


def stop_owned(container, folder):
    info = subprocess.run(["docker", "inspect", container], capture_output=True)
    if info.returncode:
        return
    engine, = json.loads(info.stdout)
    if not any(m["Destination"] == "/capture" and Path(m["Source"]) == folder for m in engine["Mounts"]):
        raise ValueError("Refusing to stop a game container outside this credit")
    subprocess.run(["docker", "stop", "-t", "2", container], check=True, stdout=subprocess.DEVNULL)


def cleanup(folder, preserve):
    name_file = folder / "actual-container"
    if not preserve and name_file.is_file():
        stop_owned(name_file.read_text(encoding="ascii").strip(), folder.resolve())


def run_native(study, row, container, case):
    engine, = json.loads(subprocess.check_output(["docker", "inspect", container]))
    pinned = ",".join(map(str, row["physical_cpu_ids"]))
    if engine["HostConfig"]["CpusetCpus"] != pinned:
        raise ValueError("Unexpected physical rollout CPU assignment")
    pid = engine["State"]["Pid"]
    cgroup = Path("/sys/fs/cgroup") / Path(f"/proc/{pid}/cgroup").read_text().strip().split(":", 2)[2].lstrip("/")
    if (cgroup / "cpu.max").read_text().split()[0] != "max":
        raise ValueError("The original native runner is CPU-bandwidth throttled")
    command = ["taskset", "-c", pinned, sys.executable, "-u", str(study / "tool/play_record.py"), str(row["seed"]), "--registered-arm", row["arm"]]
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with (case / "execution.log").open("xb") as log, (case / "cgroup.jsonl").open("x", buffering=1) as trace:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment) as process:
            deadline = time.monotonic() + 2700
            while process.poll() is None:
                print(json.dumps(dict(ns=time.monotonic_ns(), cpu=(cgroup / "cpu.stat").read_text(),
                                      memory=(cgroup / "memory.events").read_text())), file=trace)
                if time.monotonic() > deadline:
                    process.terminate()
                    try:
                        process.wait(5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise TimeoutError("The enrolled original exceeded 45 minutes")
                time.sleep(.25)
            if process.returncode:
                raise RuntimeError(f"Original native worker exited {process.returncode}")


def run_credit(study, row):
    case = study / f"{row['seed']}-{row['arm']}"
    preserve = False
    try:
        boot(row)
        container = (case / "actual-container").read_text().strip()
        run_native(study, row, container, case)
        endpoint = load(case / "finished-game.json")
        if endpoint["outcome"] == "ending":
            preserve = True
            return dict(row, status="ending-awaiting-original-verification", actual_gameplay=True, endpoint=endpoint)
        post(case)
        receipt = verify(case, True)
        return dict(row, status="verified" if receipt["passed"] else "control-not-qualified", actual_gameplay=True,
                    verified_sha256=sha(case / "verified.json"), result=receipt)
    except (ValueError, RuntimeError, OSError, AssertionError, subprocess.SubprocessError) as error:
        case.mkdir(exist_ok=True)
        preserve = (case / "native-ending-state.txt").is_file() or (case / "native-ending.png").is_file()
        (case / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return dict(row, status="technical-unknown", actual_gameplay=(case / "controls.csv").is_file(), error_type=type(error).__name__)
    finally:
        cleanup(case, preserve)


def run(study, host):
    registration = study / "protocol.json"
    plan = load(registration)
    rows = [row for row in plan["lanes"] if row["host"] == host]
    if len(rows) != 2 or [row["arm"] for row in rows] != ['wide', 'current'] or {row["seed"] for row in rows} != {21770912} or {row["role"] for row in rows} != {"train"}:
        raise ValueError("Expected one signed TRAIN runtime witness pair on this host")
    for name, expected in plan["host_asset_sha256"][host].items():
        if sha(root / name) != expected:
            raise ValueError(f"Enrolled original runtime asset differs: {name}")
    for row in rows:
        if sha(study / "policies" / f"{row['arm']}.ts") != row["sha256"]:
            raise ValueError("Enrolled candidate or parent differs")
    output = study / "dispatch.jsonl"
    with output.open("x", encoding="utf-8", buffering=1) as trace:
        for row in rows:
            if shutil.disk_usage(study).free < 8 * 1024**3:
                raise OSError("Remainder of prospectively enrolled games withheld by disk budget")
            print(json.dumps(dict(row, event="dispatch", protocol_sha256=sha(registration))), file=trace)
            result = run_credit(study, row)
            write(study / f"{row['seed']}-{row['arm']}" / "disposition.json", result)
            print(json.dumps(dict(row, event=result["status"], actual_gameplay=result["actual_gameplay"])), file=trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=("accelerator", "endeavor"))
    args = parser.parse_args()
    with (root / "record" / "study.lock").open("x") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root / "record", args.host)
