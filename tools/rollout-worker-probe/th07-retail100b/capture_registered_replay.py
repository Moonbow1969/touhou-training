"""Collect both original retail replay stage lanes in private Docker/Xvfb instances."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / "replays"))
from seal import seal


def wslpath(p):
    p = p.resolve()
    return "/mnt/" + p.drive[0].lower() + "/" + p.as_posix()[3:]


def docker(*command, capture=False):
    return subprocess.run(
        ["wsl", "-d", args.distribution, "--exec", "docker", *map(str, command)],
        check=True,
        capture_output=capture,
        timeout=55,
    )


def key(name, k, hold=".12", delay=".55"):
    docker(
        "exec",
        name,
        "sh",
        "-ec",
        f"xdotool keydown {k}; sleep {hold}; xdotool keyup {k}; sleep {delay}",
    )


def snap(name, label):
    docker("exec", name, "scrot", "-o", f"/capture/{label}.png")


def score(p):
    def extract(f):
        with Image.open(f) as im:
            a = np.array(
                im.convert("L").crop((15, 50, 399, 160)).resize((100, 32)), np.float32
            ).ravel()
        return a - a.mean()

    a = extract(p)
    b = extract(args.tools / "title-ref.png")
    return float((a @ b) / max(1, np.linalg.norm(a) * np.linalg.norm(b)))


def write(p, obj):
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    q.replace(p)


def collect(rec, stage):
    slot = rec["id"]
    tag = f"{slot:02d}-s{stage}"
    name = f"{args.container_prefix}-{tag}"
    p = d / "stages" / tag
    if (p / "source-audit.json").is_file():
        return
    p.mkdir(parents=True, exist_ok=False)
    assert shutil.disk_usage(d).free >= 2_000_000_000
    if (
        sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        > args.max_study_bytes
    ):
        raise OSError("Registered acquisition disk cap")
    src = args.sources / f"public-{slot:02d}.rpy"
    if hashlib.sha256(src.read_bytes()).hexdigest() != rec["original_sha256"]:
        raise ValueError("Registered human replay SHA differs")
    shutil.copyfile(src, p / "th7_01.rpy")
    start = time.time()
    game = args.game_dir
    binds = [
        "-v",
        f"{wslpath(game / 'th07.exe')}:/input/th07.exe:ro",
        "-v",
        f"{wslpath(game / 'th07.dat')}:/input/th07.dat:ro",
        "-v",
        f"{wslpath(args.tools)}:/tool:ro",
        "-v",
        f"{wslpath(p)}:/capture",
    ]
    docker(
        "run",
        "-d",
        "--name",
        name,
        "--rm",
        "--network",
        "none",
        "--cpus",
        "2",
        "--cpuset-cpus",
        args.cpus,
        "--memory",
        "1700m",
        "--pids-limit",
        "300",
        "--cap-add",
        "SYS_PTRACE",
        "--tmpfs",
        "/tmp:rw,exec,size=1250m",
        *binds,
        "-e",
        "DISPLAY=:73",
        "--entrypoint",
        "sh",
        args.image,
        "/tool/start.sh",
        capture=True,
    )
    try:
        for _ in range(160):
            if (p / "window").is_file():
                break
            time.sleep(0.35)
        else:
            raise RuntimeError("game window timeout")
        docker(
            "exec", name, "xdotool", "windowfocus", (p / "window").read_text().strip()
        )
        for _ in range(40):
            snap(name, "title-ready")
            if score(p / "title-ready.png") > 0.87:
                break
            time.sleep(0.3)
        else:
            raise RuntimeError("title geometry mismatch")
        time.sleep(1.5)
        key(name, "Down")
        key(name, "Down")
        snap(name, "replay-selected")
        key(name, "z")
        snap(name, "source-list")
        key(name, "z")
        snap(name, "stage-selector")
        if stage == 2:
            key(name, "Down")
        snap(name, "selected-stage")
        key(name, "z")
        snap(name, "playback-mode")
        docker(
            "exec",
            "-d",
            "-e",
            f"TH07_STAGE={stage}",
            name,
            "sh",
            "-c",
            "/tool/sensor-v2 >/capture/sensor.log 2>&1; echo $? >/capture/sensor.exit",
        )
        key(name, "z", delay="1.7")
        snap(name, "opening")
        ready = time.time()
        print(
            "Original replay started",
            tag,
            rec["author"],
            round(ready - start, 2),
            flush=True,
        )
        for _ in range(620):
            if (p / "sensor.exit").is_file():
                break
            time.sleep(1)
        else:
            raise RuntimeError("no original stage seal")
        snap(name, "after-stage")
        assert (p / "sensor.exit").read_text().strip() == "0", (
            (p / "sensor.log").read_text(),
            (p / "sensor.exit").read_text(),
        )
        write(
            p / "capture.json",
            dict(
                stage=stage,
                source=rec["source"],
                sha256=rec["original_sha256"],
                actual_lane=name,
                original=(p / "build.sha256").read_text(),
                exit="Original stage change or replay manager reset to zero after >1000 ticks",
                setup_seconds=ready - start,
                live_seconds=time.time() - ready,
            ),
        )
        seal(d, p, slot, None)
        print("ADMITTED", tag, flush=True)
    finally:
        docker("stop", "-t", "1", name, capture=True)


def dispatch(stage):
    roles = json.loads((d / "protocol.json").read_bytes())["roles"]
    for rec in roles:
        collect(rec, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=(1, 2))
    parser.add_argument(
        "--study",
        type=Path,
        required=True,
        help="directory containing the registered protocol.json",
    )
    parser.add_argument(
        "--game-dir",
        type=Path,
        required=True,
        help="private original executable and DAT",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        required=True,
        help="private registered public-NN.rpy files",
    )
    parser.add_argument(
        "--tools",
        type=Path,
        required=True,
        help="directory with start.sh, title-ref.png, sensor-v2",
    )
    parser.add_argument(
        "--image", required=True, help="existing offline Wine/Xvfb runtime image"
    )
    parser.add_argument("--distribution", default="Ubuntu-26.04")
    parser.add_argument(
        "--cpus", required=True, help="exclusive private-lane CPU affinity, e.g. 0-3"
    )
    parser.add_argument("--max-study-bytes", type=int, default=800_000_000)
    parser.add_argument(
        "--container-prefix",
        required=True,
        help="unique Docker container prefix belonging to this capture",
    )
    args = parser.parse_args()
    d = args.study.resolve()
    dispatch(args.stage)
