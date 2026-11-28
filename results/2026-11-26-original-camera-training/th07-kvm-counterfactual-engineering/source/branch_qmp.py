"""Manage the single original TH07 engineering snapshot on its private guest."""

import argparse
import json
from pathlib import Path
import re
import shutil
import socket
import time


ANCHOR = "th07-branch-anchor"
BOMB_PILOT = "th07-bomb-pilot-anchor"
SPEND_PILOT = "th07-original-spend-anchor"


def run(folder, operation, pilot=False, spend_pilot=False):
    folder = folder.resolve()
    if not re.fullmatch(r"/var/tmp/toho-th07-branch\.[A-Za-z0-9]+", str(folder)) or not (folder / "stage.qcow2").is_file():
        raise ValueError("Expected the isolated TH07 branch guest directory")
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(90)
        connection.connect(str(folder / "game-qmp.sock"))
        with connection.makefile("rb") as reader:
            greeting = json.loads(reader.readline())

            def send(command, **arguments):
                connection.sendall(json.dumps(dict(execute=command, arguments=arguments)).encode("ascii") + b"\r\n")
                while True:
                    message = json.loads(reader.readline())
                    if "error" in message:
                        raise RuntimeError(message["error"])
                    if "return" in message:
                        return message["return"]

            send("qmp_capabilities")
            kvm = send("query-kvm")
            if kvm != {"enabled": True, "present": True}:
                raise RuntimeError(f"Missing exact KVM acceleration: {kvm}")
            start = send("query-status")
            if operation in ("pause", "resume"):
                if bool(start["running"]) == (operation == "pause"):
                    send("stop" if operation == "pause" else "cont")
            if operation in ("save", "restore"):
                anchor = SPEND_PILOT if spend_pilot else BOMB_PILOT if pilot else ANCHOR
                listing = send("human-monitor-command", **{"command-line": "info snapshots"})
                exists = anchor in listing
                if (operation == "save") == exists:
                    raise ValueError("Expected a single fresh save or exact existing TH07 snapshot")
                maximum_initial_gib = 6 if spend_pilot else 5 if pilot else 3
                if operation == "save" and (shutil.disk_usage(folder).free < 8 * 1024**3
                    or (folder / "stage.qcow2").stat().st_size > maximum_initial_gib * 1024**3):
                    raise RuntimeError("Outside the isolated branch disk budget")
                if start["running"]:
                    send("stop")
                command = "savevm" if operation == "save" else "loadvm"
                before = time.perf_counter_ns()
                result = send("human-monitor-command", **{"command-line": f"{command} {anchor}"})
                elapsed = (time.perf_counter_ns() - before) / 1e6
                if result.strip():
                    raise RuntimeError(result)
                if anchor not in send("human-monitor-command", **{"command-line": "info snapshots"}):
                    raise RuntimeError("The exact engineering snapshot was not preserved")
                print(json.dumps(dict(operation=operation, ms=elapsed, overlay_bytes=(folder / "stage.qcow2").stat().st_size)))
            print(json.dumps(dict(kvm=kvm, version=greeting["QMP"]["version"]["qemu"], status=send("query-status"))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("operation", choices=("status", "pause", "resume", "save", "restore"))
    pilot = cli.add_mutually_exclusive_group()
    pilot.add_argument("--bomb-pilot", action="store_true")
    pilot.add_argument("--spend-pilot", action="store_true")
    args = cli.parse_args()
    run(args.folder, args.operation, args.bomb_pilot, args.spend_pilot)
