"""Replay one published engineering camera tape through the bounded C collector without running a game."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from build import TAPE, build, sha


def validate(parent, words, camera, destination):
    if sha(words) != TAPE or sha(camera) != "f1c6cea319480d59740b627f15fd0f3ba9e7ed6adc9d525b4fedeb5fab89b71f":
        raise ValueError("The recorded inputs differ from the published fixture")
    expected = camera.read_bytes()
    reference = struct.unpack("<30H", words.read_bytes())
    here = Path(__file__).resolve().parent
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        writer = root / "source"
        build(parent, words, writer)
        binary = writer / "fixture"
        subprocess.run(["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-O2",
                        "-I", writer, here / "fixture.c", "-o", binary], check=True)
        for mode in ("local", "relay"):
            area = root / mode
            area.mkdir()
            subprocess.run([binary, mode, camera], cwd=area, check=True)
            raw = (area / "guest-fixed-packets.bin").read_bytes()
            indices = range(31)
            pixels = b"".join(raw[i*13856+32:(i+1)*13856] for i in indices)
            if pixels != expected or len(raw) != 31 * 13856:
                raise ValueError("The collector changed the source camera bytes")
            rows = list(csv.DictReader((area / "guest-fixed-timing.csv").read_text().splitlines()))
            if [(int(r["native_tick"]),int(r["mask"])) for r in rows] != [(128+4*i,m) for i,m in enumerate(reference)]:
                raise ValueError("The native mask tape changed")
            results.append(dict(mode=mode,fixture_masks=30,fixture_cameras=31,
                                source_camera_bytes=len(pixels),packet_sha256=hashlib.sha256(raw).hexdigest(),
                                seal=(area/"guest-fixed.sealed").read_text().strip()))
    destination.write_text(json.dumps(dict(real_new_games=0,preexisting_camera_sha256=sha(camera),
                                          source_words_sha256=sha(words),fixtures=results),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "words", "camera", "destination"):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    validate(a.parent.resolve(),a.words.resolve(),a.camera.resolve(),a.destination)
