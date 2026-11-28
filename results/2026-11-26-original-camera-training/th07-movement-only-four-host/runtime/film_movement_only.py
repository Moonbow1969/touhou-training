"""Render original actor cameras side by side at common Stage 1 native times."""

import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from film import font
from score_history import read, sha


def read_cameras(studies, report):
    cases = {}
    for study in studies:
        for row in read(study / "protocol.json")["lanes"]:
            cases[row["seed"], row["arm"]] = study / "raw" / f"{row['seed']}-{row['arm']}"
    parallel = []
    for pair in report["individual_pairs"]:
        row = [pair[arm] for arm in ("reference", "movement")]
        cameras = []
        for outcome in row:
            frame_by_tick = {}
            if outcome["known_endpoint"]:
                folder = cases[outcome["seed"], outcome["arm"]]
                with np.load(folder / "policy-trace.npz", allow_pickle=False) as trace:
                    t = trace["native_tick"]
                    stage_bound = np.flatnonzero(np.diff(t) <= 0)
                    stop = int(stage_bound[0] + 1) if len(stage_bound) else len(t)
                    frame_by_tick = dict(zip(t[:stop], trace["frames"][:stop], strict=True))
            cameras.append((outcome, frame_by_tick))
        parallel.append(cameras)
    return parallel


def movie(report, studies, output):
    pairs = read_cameras(studies, read(report))
    width, height = 670, 54 + len(pairs) * 248
    span = max(r["stage1_native_ticks"] for pair in pairs for r, _ in pair if r["known_endpoint"])
    large, small = font(21), font(15)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
               f"{width}x{height}", "-framerate", "15", "-i", "-", "-c:v", "libx264", "-preset", "fast",
               "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for step in range(4, span + 8, 4):
            image = Image.new("RGB", (width, height), "#15212B")
            draw = ImageDraw.Draw(image)
            draw.text((18, 5), "TH07 Normal Reimu A · Original camera input", font=large, fill="#F0F6FA")
            draw.text((18, 31), f"Stage 1 native tick {step:,} · 15 decisions/s at 1×", font=small, fill="#B7C9D3")
            for pair_nr, pair in enumerate(pairs):
                for arm_nr, (outcome, frames) in enumerate(pair):
                    x, y = 18 + arm_nr * 328, 53 + pair_nr * 248
                    label = "Shared-cache reference" if arm_nr == 0 else "Visual-history Movement only"
                    draw.text((x, y), f"{outcome['host'].title()}  ·  {label}", font=small,
                              fill="#83C3D6" if arm_nr == 0 else "#F2B485")
                    box = (x, y + 22, x + 313, y + 239)
                    draw.rectangle(box, fill="#0B1218")
                    if step in frames:
                        pixels = Image.fromarray(frames[step]).resize((180, 210), Image.Resampling.NEAREST)
                        image.paste(pixels, (x + 67, y + 25))
                    elif outcome["known_endpoint"] and step > outcome["stage1_native_ticks"]:
                        mark = "Stage 2" if outcome["stage2"] else "Game Over"
                        draw.text((x + 21, y + 116), f"{mark} at {outcome['stage1_native_ticks']:,}", font=small,
                                  fill="#F0F6FA")
                    else:
                        draw.text((x + 21, y + 116), "No exact verified camera", font=small, fill="#B7C9D3")
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Original-camera video encoding failed")
    subprocess.run([ffmpeg, "-v", "error", "-i", str(output), "-f", "null", "-"], check=True)
    receipt = {"asset": output.name, "bytes": output.stat().st_size, "sha256": sha(output), "fps": 15,
               "native_tick_stride": 4, "viewport": "Original 96x112 learned-policy camera", "summary_sha256": sha(report)}
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("studies", type=Path, nargs="+")
    args = parser.parse_args()
    movie(args.report, args.studies, args.output)
