"""Measure lossless training-tape compression on complete original TH07 credits."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import zstandard as zstd

from scripts.th07_retail_fragment_intake import require, sha


CHUNK = 64
COHORTS = ("th07-ordinary-contact-train", "th07-ordinary-contact-expansion")
MODES = ((1, "raw"), (3, "raw"), (1, "sub"), (3, "sub"), (1, "xor"), (3, "xor"))
VIDEO = {"x264-lossless": ("-c:v", "libx264", "-qp", "0", "-preset", "ultrafast"),
         "ffv1": ("-c:v", "ffv1", "-level", "3")}


def transform(frames, method):
    if method == "raw":
        return frames
    op = np.subtract if method == "sub" else np.bitwise_xor
    encoded = frames.copy()
    for begin in range(0, len(frames), CHUNK):
        end = min(len(frames), begin + CHUNK)
        encoded[begin + 1:end] = op(frames[begin + 1:end], frames[begin:end - 1])
    return encoded


def decode(frames, method):
    if method == "raw":
        return frames
    op = np.add if method == "sub" else np.bitwise_xor
    for begin in range(0, len(frames), CHUNK):
        end = min(len(frames), begin + CHUNK)
        frames[begin:end] = op.accumulate(frames[begin:end], axis=0, dtype=np.uint8)
    return frames


def roundtrip(arrays, method, level):
    start = time.perf_counter()
    raw = BytesIO()
    np.savez(raw, **(arrays | {"frames": transform(arrays["frames"], method)}))
    coded = zstd.ZstdCompressor(level=level).compress(raw.getbuffer())
    encode_ms = 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    with np.load(BytesIO(zstd.ZstdDecompressor().decompress(coded)), allow_pickle=False) as packed:
        expected = {key: packed[key] for key in packed.files}
    expected["frames"] = decode(expected["frames"], method)
    decode_ms = 1000 * (time.perf_counter() - start)
    require(expected.keys() == arrays.keys()
            and all(val.dtype == expected[k].dtype and np.array_equal(val, expected[k]) for k, val in arrays.items()),
            "Lossless transport failed to reproduce an original training array")
    return dict(method=method, level=level, bytes=len(coded), encode_ms=encode_ms, decode_ms=decode_ms)


def video_roundtrip(ffmpeg, arrays, codec, flags):
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    frames = arrays["frames"]
    n, height, width = frames.shape
    source = frames.tobytes()
    start = time.perf_counter()
    packet = subprocess.run(
        [*cmd, "-f", "rawvideo", "-pix_fmt", "gray", "-video_size", f"{width}x{height}", "-framerate", "15",
         "-i", "pipe:0", "-threads", "1", *flags, "-pix_fmt", "gray", "-g", str(CHUNK), "-f", "matroska", "pipe:1"],
        input=source, capture_output=True, check=True,
    ).stdout
    metadata = BytesIO()
    np.savez(metadata, **{name: arr for name, arr in arrays.items() if name != "frames"})
    metadata = zstd.ZstdCompressor(level=1).compress(metadata.getbuffer())
    encode_ms = 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    images = subprocess.run(
        [*cmd, "-threads", "1", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
        input=packet, capture_output=True, check=True,
    ).stdout
    with np.load(BytesIO(zstd.ZstdDecompressor().decompress(metadata)), allow_pickle=False) as restored:
        require(len(images) == n * width * height and images == source and
                all(restored[k].dtype == arrays[k].dtype and np.array_equal(restored[k], arrays[k]) for k in restored.files),
                "Standard lossless video and metadata transport changed the original tape")
    decode_ms = 1000 * (time.perf_counter() - start)
    return dict(method=codec, level=None, bytes=len(packet) + len(metadata), encode_ms=encode_ms, decode_ms=decode_ms)


def run(study, path, video):
    ffmpeg = shutil.which("ffmpeg")
    if video and not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    records = []
    for name in COHORTS:
        cases = study / name
        protocol = cases / "protocol.json"
        plan = json.loads(protocol.read_bytes())
        for lane in plan["lanes"]:
            folder = cases / "raw" / f"{lane['seed']}-{lane['arm']}"
            archive = folder / "policy-trace.npz"
            transfer = json.loads((folder / "source-transfer.json").read_bytes())
            require(transfer["seed"] == lane["seed"] and transfer["protocol_sha256"] == sha(protocol)
                    and sha(archive) == transfer["member_sha256"]["policy-trace.npz"], "Frozen original training tape changed")
            with np.load(archive, allow_pickle=False) as block:
                arrays = {key: block[key] for key in block.files}
            require(arrays["frames"].dtype == np.uint8, "Only original byte-format cameras may be transformed")
            row = dict(seed=lane["seed"], decisions=len(arrays["frames"]), archive_bytes=archive.stat().st_size,
                       verified_original_npz_sha256=sha(archive),
                       codecs=[roundtrip(arrays, method, level) for level, method in MODES])
            if video:
                row["codecs"].extend(video_roundtrip(ffmpeg, arrays, codec, flags) for codec, flags in VIDEO.items())
            records.append(row)
            print(json.dumps(row), flush=True)
    baseline = sum(r["archive_bytes"] for r in records)
    pool = []
    for variants in zip(*(r["codecs"] for r in records), strict=True):
        size = sum(c["bytes"] for c in variants)
        pool.append(dict(method=variants[0]["method"], level=variants[0]["level"], bytes=size,
                         savings_from_original_npz=1 - size / baseline,
                         total_encode_ms=sum(c["encode_ms"] for c in variants),
                         total_decode_ms=sum(c["decode_ms"] for c in variants)))
    result = dict(scope="Offline transport benchmark only. Candidate payloads use NumPy and Zstandard, or lossless "
                  "Matroska video plus NumPy/Zstandard decision metadata. Immutable NPZ files remain the original sources.",
                  baseline_bytes=baseline, block_decisions=CHUNK, rows=records, pool=pool)
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(json.dumps(pool), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "path"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--video", action="store_true")
    run(**vars(cli.parse_args()))
