"""Measure lossless long-window transport on existing native gzip TAR archives."""

import argparse
import gzip
import hashlib
from pathlib import Path
import time

import zstandard as zstd

from scripts.fit_th07_covariate_temporal_sft import dump
from scripts.th07_retail_fragment_intake import require, sha


def content(stream):
    digest = hashlib.sha256()
    length = 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
        length += len(block)
    return length, digest.hexdigest()


def wire(source, options, path):
    with gzip.open(source, "rb") as gzip_bytes:
        raw_length, raw_hash = content(gzip_bytes)
    start = time.perf_counter()
    with gzip.open(source, "rb") as gzip_bytes, path.open("xb") as encoded:
        zstd.ZstdCompressor(compression_params=options).copy_stream(gzip_bytes, encoded, size=raw_length)
    encode_seconds = time.perf_counter() - start
    start = time.perf_counter()
    with path.open("rb") as encoded, zstd.ZstdDecompressor().stream_reader(encoded) as decoded:
        require(content(decoded) == (raw_length, raw_hash), "Native raw TAR bytes were altered")
    decode_seconds = time.perf_counter() - start
    original, compressed = source.stat().st_size, path.stat().st_size
    return dict(verified_raw_tar_bytes=raw_length, verified_raw_tar_sha256=raw_hash,
                native_gzip_bytes=original, input_archive_sha256=sha(source), encoded_bytes=compressed,
                added_fraction=compressed/original-1, gzip_read_plus_zstd_encode_seconds=encode_seconds,
                zstd_decode_plus_sha256_seconds=decode_seconds, exact=True)


def run(sources, staging, output):
    staging.mkdir(exist_ok=False)
    presets = (("zstd3", 3, {}), ("zstd3-long128", 3, dict(window_log=27, enable_ldm=True)),
               ("zstd6-long128", 6, dict(window_log=27, enable_ldm=True)))
    receipts = []
    for source in sources:
        credit = int(source.parent.name)
        for mode, level, extra in presets:
            options = zstd.ZstdCompressionParameters.from_level(level, **extra)
            evidence = wire(source, options, staging / f"{credit}-{mode}.tar.zst")
            receipts.append(dict(seed=credit, mode=mode, **evidence))
    dump(output, dict(role="lossless transport on signed physical archives", zstd=zstd.__version__, receipts=receipts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("staging", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("sources", type=Path, nargs="+")
    options = cli.parse_args()
    run(options.sources, options.staging, options.output)
