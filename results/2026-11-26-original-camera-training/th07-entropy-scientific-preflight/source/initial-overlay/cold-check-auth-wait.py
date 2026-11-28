"""Run a genuine boot-only probe and preserve evidence from our own guest."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time


CASE = Path(__file__).resolve().parent
MIN_HOST_KIB = 1536 * 1024


def host_memory():
    info = Path("/proc/meminfo").read_text().splitlines()
    values = {line.split()[0][:-1]: int(line.split()[1]) for line in info}
    full = Path("/proc/pressure/memory").read_text().splitlines()[1]
    return values["MemAvailable"], values["SwapFree"], float(full.split()[1].split("=")[1])


def record(name, data):
    dst = CASE / name
    temp = dst.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.rename(dst)


def own_guest():
    name = f"moonbow-th07-route-ent-{CASE.suffix[1:]}"
    if not (CASE / "container-id").is_file():
        return None
    expected = (CASE / "container-id").read_text().strip()
    actual = subprocess.check_output(["docker", "inspect", "--format", "{{.Id}}", name],
                                     text=True, timeout=12).strip()
    if expected != actual or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise RuntimeError("the isolated container identity changed")
    return expected


def monitored(args, log, samples, limit):
    start = time.monotonic()
    pressure_start = None
    with (CASE / log).open("x") as stream, subprocess.Popen(
            args, cwd=CASE, stdout=stream, stderr=subprocess.STDOUT) as proc:
        while proc.poll() is None:
            available, swap, pressure = host_memory()
            samples.append({"elapsed_seconds": round(time.monotonic() - start, 2),
                            "available_kib": available, "swap_free_kib": swap,
                            "memory_full_pressure_avg10": pressure})
            if available < MIN_HOST_KIB or pressure > 1.0:
                if pressure_start is None:
                    pressure_start = time.monotonic()
                if time.monotonic() - pressure_start > 4:
                    proc.terminate()
                    raise RuntimeError("host memory reservation crossed its sustained floor")
            else:
                pressure_start = None
            if time.monotonic() - start > limit:
                proc.terminate()
                raise TimeoutError(f"{log} exceeded its time limit")
            time.sleep(.5)
        if proc.returncode:
            raise RuntimeError(f"{log} exited with {proc.returncode}")
    return time.monotonic() - start


def runtime_state(container):
    info = json.loads(subprocess.check_output(["docker", "inspect", container], timeout=12))[0]
    config = info["HostConfig"]
    listeners = subprocess.check_output(["ss", "-H", "-ltn", "sport = :24451"], text=True).splitlines()
    if len(listeners) != 1 or listeners[0].split()[3] != "127.0.0.1:24451":
        raise ValueError("private guest SSH listener failed the loopback gate")
    if config["Memory"] != 2300 * 2**20 or config["MemorySwap"] != config["Memory"]:
        raise ValueError("guest memory resource bounds did not take effect")
    if config["CpusetCpus"] != "3,5" or config["Privileged"] or not config["ReadonlyRootfs"]:
        raise ValueError("guest containment assertions failed")
    pressure = Path("/proc/pressure/io").read_text().splitlines()
    ident = info["State"]["Pid"]
    cgroup = Path(f"/proc/{ident}/cgroup").read_text().split(":")[-1].strip()
    physical = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
    peak = int((physical / "memory.peak").read_text()) if (physical / "memory.peak").exists() else None
    return {"private_listener": True, "qmp_scope_mode": oct(CASE.stat().st_mode & 0o777),
            "guest_vcpus": 2, "qemu_host_cpus": [3, 5], "guest_mib": 1664,
            "docker_memory_mib": config["Memory"] // 2**20, "docker_swap_allowed": False,
            "docker_memory_peak_bytes": peak, "host_io_pressure": pressure}


def main():
    if not re.fullmatch(r"/var/tmp/toho-th07-route-ent\.[A-Za-z0-9]{8}", str(CASE)):
        raise ValueError("unexpected case scope")
    reconciled_pin = sys.argv[1:] == ["--reconcile-pin"]
    restart = sys.argv[1:] == ["--restart-provisioned"] or reconciled_pin
    if sys.argv[1:] and not restart:
        raise ValueError("unexpected boot mode")
    stem = "boot-auth-wait-" if reconciled_pin else "restart-" if restart else ""
    proof = {"host": "Entropy", "purpose": "Boot-only original runtime and two guest restores",
             "restarted_provisioned_overlay": restart,
             "original_started": False, "source_roles_admitted": 0,
             "started_utc": datetime.now(timezone.utc).isoformat(), "host_duration_seconds": {}}
    samples = {}
    try:
        boot = ["bash", "start.sh"]
        if restart:
            prior = "pin-reconciled-cold-host-check.json" if reconciled_pin else "cold-host-check.json"
            previous = json.loads((CASE / prior).read_text())
            if previous["pass"] or not previous["stopped_own_vm_after_save"]:
                raise ValueError("restart requires a retained closed boot-only first attempt")
            if (CASE / "readiness.json").exists() or host_memory()[0] < 4194304 or host_memory()[2] > .1:
                raise ValueError("requalification requires a fresh guest proof and quiet host")
            console_keep = "pin-reconciled-failed-console.log" if reconciled_pin else "fresh-failed-console.log"
            with (CASE / console_keep).open("xb") as file:
                file.write((CASE / "guest-console.log").read_bytes())
            boot = ["docker", "start", own_guest()]
        guest = "check_guest_full.py" if reconciled_pin else "check_guest.py"
        for label, command, limit in (
                ("boot", boot, 90),
                ("guest", [sys.executable, guest], 290)):
            samples[label] = []
            proof["host_duration_seconds"][label] = monitored(command, f"{stem}{label}.log", samples[label], limit)
        proof["runtime"] = runtime_state(own_guest())
        proof["guest"] = json.loads((CASE / "readiness.json").read_text())
        proof["pass"] = True
        proof["reserved_paused_for_registered_seed"] = 21772151
    except BaseException as exc:
        proof["failure"] = str(exc)
        proof["pass"] = False
        raise
    finally:
        ident = own_guest()
        if ident and not proof["pass"]:
            try:
                subprocess.run(["docker", "stop", "-t", "15", ident], check=True, timeout=30, capture_output=True)
                proof["stopped_own_vm_after_save"] = subprocess.check_output(
                    ["docker", "inspect", "--format", "{{.State.Running}}", ident],
                    text=True, timeout=12).strip() == "false"
            except (subprocess.SubprocessError, OSError) as error:
                proof["stopped_own_vm_after_save"] = False
                proof["stop_failure"] = str(error)
                proof["pass"] = False
        proof["host_available_min_kib"] = min((sample["available_kib"]
                                              for observations in samples.values() for sample in observations),
                                             default=None)
        proof["final_host_available_kib"] = host_memory()[0]
        proof["owned_case_allocated_bytes"] = sum(p.stat().st_blocks * 512 for p in CASE.iterdir() if p.is_file())
        proof["closed_utc"] = datetime.now(timezone.utc).isoformat()
        record(f"{stem}cold-host-check.json", proof)
        record(f"{stem}host-telemetry.json", samples)


if __name__ == "__main__":
    main()
