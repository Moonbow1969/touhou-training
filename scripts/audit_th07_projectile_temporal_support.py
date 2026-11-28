"""Compare candidate subframe offsets against a single original's full-resolution pixels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.audit_th07_projectile_calibration import HEADER, HEIGHT, PROJECTILES, WIDTH, exact
from scripts.th07_retail_fragment_intake import sha


LAGS = (-1, 0, 1, 2, 3)


def contrast(image, x, y):
    cx, cy = round(x), round(y)
    if not (5 <= cx < WIDTH - 5 and 5 <= cy < HEIGHT - 5):
        return np.nan
    patch = image[cy - 4:cy + 5, cx - 4:cx + 5]
    core = patch[3:6, 3:6]
    border = np.concatenate((patch[0], patch[-1], patch[1:-1, 0], patch[1:-1, -1]))
    return np.linalg.norm(core.mean((0, 1)) - border.mean(0))


def collect(path):
    result = defaultdict(list)
    with path.open("rb") as stream:
        while prefix := stream.read(HEADER.size):
            _, tick, n, _, _, _, image_bytes, _, _, _, _ = HEADER.unpack(prefix)
            objects = np.frombuffer(exact(stream, n * PROJECTILES.itemsize), dtype=PROJECTILES)
            image = np.frombuffer(exact(stream, image_bytes), dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)
            image = image[:, :, :3].astype(np.float32)
            for row in objects[(objects["state"] == 1) & (objects["draw"] == 1)]:
                x, y, vx, vy = (float(row[k]) for k in ("x", "y", "vx", "vy"))
                if 12 < x < WIDTH - 12 and 12 < y < HEIGHT - 12 and .75 < np.hypot(vx, vy) < 7:
                    response = [contrast(image, x - lag * vx, y - lag * vy) for lag in LAGS]
                    if np.isfinite(response).all():
                        result[tick].append(response)
    return result


def main(sidecar, output):
    frames = collect(sidecar)
    all_objects = np.concatenate(list(frames.values()), axis=0)
    per_frame = np.asarray([np.median(group, axis=0) for group in frames.values()])
    delta = per_frame - per_frame[:, 1:2]
    receipt = {
        "scope": "Retrospective qualitative spatial association in one physical original credit. Linear velocity offsets are only candidates. Local contrast can originate from other sprites. No independent renderer time or exact heatmap labels follow.",
        "raw_sidecar_sha256": sha(sidecar),
        "native_tick_lag_candidate": LAGS,
        "native_original_credits": 1,
        "frame_count_with_detected_centers": len(frames),
        "object_frame_entries": len(all_objects),
        "median_pixel_local_RGB_contrast_units_pooled": np.median(all_objects, axis=0).tolist(),
        "strongest_candidate_object_frame_counts": np.bincount(all_objects.argmax(1), minlength=len(LAGS)).tolist(),
        "frame_equal_weight_median_delta_from_zero": np.median(delta, axis=0).tolist(),
        "strongest_candidate_equal_frame_counts": np.bincount(per_frame.argmax(1), minlength=len(LAGS)).tolist(),
        "frames": [{"tick": k, "entries": len(rows), "median_anonymous_local_contrast": np.median(rows, axis=0).tolist()}
                   for k, rows in frames.items()],
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sidecar", type=Path)
    cli.add_argument("output", type=Path)
    main(**vars(cli.parse_args()))
