"""Independently qualify one exact original TH07 human Stage 1 and select a common 2×2 training denominator."""

from pathlib import Path
import gzip
import hashlib
import json
import struct
import sys
import numpy as np
from PIL import Image

import argparse

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent), str(here.parents[3] / "replays")]
from seal import source_info, direction


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def emit(p, record):
    temp = p.with_suffix(".pending")
    temp.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    temp.replace(p)


def times(ns):
    return {
        k: float(v)
        for k, v in zip(
            ("median", "p95", "p99", "maximum"),
            np.percentile(ns * 1e-6, [50, 95, 99, 100]),
        )
    }


def main(slot):
    reg = read(d / "protocol.json")
    rec = next(r for r in reg["roles"] if r["id"] == slot)
    p = args.case.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    def artifact(name):
        return (args.output if name == "training-labels.npz" else p) / name

    cap = read(p / "capture.json")
    assert (
        rec["role"] == "train"
        and sha(args.replay) == cap["sha256"] == rec["original_sha256"]
    )
    builds = {
        l.split()[1]: l.split()[0]
        for l in (p / "build.sha256").read_text().splitlines()
    }
    assert builds == {
        "th07.exe": reg["executable_sha256"],
        "th07.dat": reg["data_sha256"],
    }
    assert (p / "sensor.exit").read_text().strip() == "0"
    words, snapshot, score = source_info(args.replay, 1)
    clock = np.loadtxt(p / "clock.csv", delimiter=",", dtype=np.int64)
    tick, word, previous, marked, stage, gt, flags, cursor, base, manager = clock.T
    assert (
        tick[0] <= 12
        and abs(len(words) - tick[-1]) <= 24
        and np.all(tick % 4 == 0)
        and np.all(np.diff(tick) > 0)
    )
    assert (
        np.all(stage == 1)
        and np.all(flags == 12)
        and np.all(manager > 0)
        and np.array_equal(gt, tick)
        and np.all(cursor - base == 44 + 4 * tick)
    )
    assert np.array_equal(word, words[tick - 1]) and np.array_equal(
        previous, words[tick - 2]
    )
    l = np.frombuffer(
        gzip.decompress((p / "gray.raw.gz").read_bytes()), np.uint8
    ).reshape(-1, 112, 96)
    h = np.frombuffer(
        gzip.decompress((p / "gray-192.raw.gz").read_bytes()), np.uint8
    ).reshape(-1, 224, 192)
    cost = np.loadtxt(p / "writer-cost.csv", delimiter=",", dtype=np.int64)
    time_log = np.loadtxt(p / "timing.csv", delimiter=",", dtype=np.int64)
    assert (
        len(h) == len(l) == len(tick)
        and np.array_equal(tick, cost[:, 0])
        and np.array_equal(tick, time_log[:, 0])
    )
    witnesses = []
    with gzip.open(p / "crop-witness.bgra.gz", "rb") as f:
        while data := f.read(4):
            tok = struct.unpack("<I", data)[0]
            i = int(np.searchsorted(tick, tok))
            assert i < len(tick) and tick[i] == tok and marked[i]
            raw = f.read(384 * 448 * 4)
            im = Image.frombytes("RGB", (384, 448), raw, "raw", "BGRX").convert("L")
            assert np.array_equal(
                l[i], np.asarray(im.resize((96, 112), Image.Resampling.BOX))
            ) and np.array_equal(
                h[i], np.asarray(im.resize((192, 224), Image.Resampling.BOX))
            )
            witnesses.append(
                dict(index=i, tick=tok, sha256=hashlib.sha256(raw).hexdigest())
            )
    assert [x["index"] for x in witnesses] == np.flatnonzero(marked).tolist() and len(
        witnesses
    ) >= 5
    coords = np.fromfile(p / "native.bin", "<f4").reshape(-1, 5, 2)
    assert len(coords) == len(tick) and np.isfinite(coords).all()
    xy = coords[:, 0]
    err = [
        np.max(np.abs((coords[:, i] + coords[:, j]) / 2 - xy), axis=1)
        for i, j in [(1, 2), (3, 4)]
    ]
    good = (
        np.all((xy >= 0) & (xy <= [384, 448]), axis=1)
        & (err[0] < 0.02)
        & (err[1] < 0.02)
    )
    valid = (
        np.lib.stride_tricks.sliding_window_view(np.diff(tick) == 4, 4).all(1)
    ) & np.lib.stride_tricks.sliding_window_view(good, 5).all(1)
    rows = np.flatnonzero(valid) + 4
    rows = rows[tick[rows] + 3 < len(words)]
    assert len(rows) > 300
    t = tick[rows]
    ch = words[t].astype(int)
    edge = np.diff(((words >> 1) & 1).astype(int), prepend=0) > 0
    act = np.stack(
        [
            direction(ch),
            (ch >> 2) & 1,
            ch & 1,
            np.any(edge[t[:, None] + np.arange(4)], axis=1),
        ],
        axis=1,
    ).astype("u1")
    np.savez_compressed(
        args.output / "training-labels.npz",
        decision_row=rows.astype("i4"),
        native_tick=t.astype("i4"),
        action=act,
        five_native_frame_rows=(rows[:, None] + np.arange(-4, 1)).astype("i4"),
        xy_at_camera_native=xy[rows].astype("f4"),
        # Raw key words let an independent reader reconstruct targets without a retail binary.
        stage_replay_words=words.astype("u2"),
        all_camera_native_ticks=tick.astype("i4"),
    )
    info = (p / "sensor.log").read_text().splitlines()
    qh = int(next(r for r in info if r.startswith("queue_high_water=")).split("=")[-1])
    assert 1 <= qh <= 12
    files = [
        "gray.raw.gz",
        "gray-192.raw.gz",
        "crop-witness.bgra.gz",
        "training-labels.npz",
        "native.bin",
        "build.sha256",
        "clock.csv",
        "timing.csv",
        "writer-cost.csv",
        "sensor.log",
        "capture.json",
        "opening.png",
        "selected-stage.png",
        "after-stage.png",
        "playback-mode.png",
        "sensor.exit",
    ]
    result = dict(
        role="train",
        admitted=True,
        author=rec["author"],
        source_id=slot,
        source_group=rec["source_group"],
        physical_lane=("A" if slot in reg["lane_A"] else "B"),
        source=rec["source"],
        source_sha256=rec["original_sha256"],
        protocol_sha256=sha(d / "protocol.json"),
        replay_input_records=len(words),
        source_stage=1,
        first_native_tick=int(tick[0]),
        last_native_tick=int(tick[-1]),
        observed_camera_rows=len(tick),
        current_equal=int(np.sum(word == words[tick - 1])),
        previous_equal=int(np.sum(previous == words[tick - 2])),
        cursor_equal=int(np.sum(cursor - base == 44 + 4 * tick)),
        independent_reference_crops=witnesses,
        complete_five_frame_four_action_rows=len(rows),
        valid_xy_rows=int(good.sum()),
        movement_classes=np.bincount(act[:, 0], minlength=9).tolist(),
        bomb_positive_windows=int(act[:, 3].sum()),
        consecutive_intervals=int(np.sum(np.diff(tick) == 4)),
        recording_coverage=float(len(tick) / ((tick[-1] - tick[0]) // 4 + 1)),
        gzip_worker_queue_high_water=qh,
        wall_seconds=float((time_log[-1, 1] - time_log[0, 1]) / 1e9),
        actual_native_ticks_per_second=float(
            (tick[-1] - tick[0]) * 1e9 / (time_log[-1, 1] - time_log[0, 1])
        ),
        normal_capture_ms=times((time_log[:, -1] - time_log[:, 1])[marked == 0]),
        capture_all_ms=times(time_log[:, -1] - time_log[:, 1]),
        writer_ms=times(cost[:, 2] - cost[:, 1]),
        queue_submit_ms=times(time_log[:, -1] - time_log[:, 5]),
        jpeg_or_game_assets=False,
        storage_bytes={f: artifact(f).stat().st_size for f in files},
        files_sha256={f: sha(artifact(f)) for f in files},
    )
    emit(args.output / "source-audit.json", result)
    print("SEALED", slot, len(tick), len(rows), qh, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="separate directory for regenerated labels and receipt",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        required=True,
        help="Registered original public replay with matching SHA",
    )
    parser.add_argument("slot", type=int)
    args = parser.parse_args()
    d = args.study
    main(args.slot)
