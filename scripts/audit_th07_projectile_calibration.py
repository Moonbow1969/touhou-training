"""Verify the physical custody and illustrate the original projectile/camera observations."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw

from scripts.th07_retail_fragment_intake import require, sha, table


HEADER = struct.Struct("<8I3Q")
PROJECTILES = np.dtype([(k, "<u4") for k in ("slot", "state", "draw", "collision_type", "sprite")]
                       + [(k, "<f4") for k in ("x", "y", "vx", "vy")])
HEIGHT = 448
WIDTH = 384
EXPECTED = tuple(range(720, 2320, 8))


def exact(stream, size):
    raw = stream.read(size)
    require(len(raw) == size, "Truncated original projectile witness")
    return raw


def montage(frames, output):
    if not frames:
        return
    columns = 4
    cell_width, cell_height = 216, 280
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "#151c28")
    canvas = ImageDraw.Draw(sheet)
    for i, (rgb, tick, labels) in enumerate(frames):
        screen = Image.fromarray(rgb.copy(), mode="RGB")
        marks = ImageDraw.Draw(screen)
        for x, y in zip(labels["x"], labels["y"], strict=True):
            marks.ellipse((float(x) - 5, float(y) - 5, float(x) + 5, float(y) + 5),
                          outline="#55f5ed", width=1)
        offset_x, offset_y = (i % columns) * cell_width, (i // columns) * cell_height
        sheet.paste(screen.resize((192, 224)), (offset_x + 12, offset_y + 34))
        canvas.text((offset_x + 12, offset_y + 12), f"Tick {tick}  |  {len(labels)} marked centers", fill="#f2f4f5")
    sheet.save(output)


def audit(folder, output, sheet):
    disposition = json.loads((folder / "disposition.json").read_bytes())
    capture = folder / "projectile-sidecar.bin"
    require(sha(capture) == disposition["projectile_sidecar_sha256"], "Projectile sidecar changed during transport")
    camera = table(folder / "controls.csv")
    live = table(folder / "native-input.csv")
    state_indices = np.searchsorted(live["ns"], camera["camera_ns"], side="right") - 1
    controls = {int(row["tick"]): int(row["camera_ns"]) for row, index in zip(camera, state_indices, strict=True)
                if index >= 0 and live[index]["stage"] == 1 and row["tick"] in EXPECTED}
    chosen = {720, 920, 1120, 1320, 1520, 1720, 1920, 2120}
    metadata, plates = [], []
    with capture.open("rb") as stream:
        while prefix := stream.read(HEADER.size):
            require(len(prefix) == HEADER.size, "Truncated projectile packet header")
            stage, tick, count, cached, drawn, sentinel, image_bytes, _, camera_ns, begin, end = HEADER.unpack(prefix)
            require(stage == 1 and tick in EXPECTED and sentinel == 6 and image_bytes == WIDTH * HEIGHT * 4,
                    "Projectile witness left its frozen native assignment")
            require(0 <= count <= 1024 and 0 <= cached <= 1024 and 0 <= drawn <= 1024,
                    "Projectile pool counter outside the exact size")
            require(tick in controls and controls[tick] == camera_ns and camera_ns <= begin <= end,
                    "Projectile camera receipt differs from the original policy camera")
            slot = np.searchsorted(live["ns"], camera_ns, side="right") - 1
            require(slot >= 0 and live[slot]["stage"] == 1 and live[slot]["tick"] == tick
                    and live[slot]["stageclock"] == tick, "Same original native tick was not verified")
            objects = np.frombuffer(exact(stream, count * PROJECTILES.itemsize), dtype=PROJECTILES)
            require(drawn == int(objects["draw"].sum()) and len(np.unique(objects["slot"])) == len(objects)
                    and np.all(objects["slot"] < 1024) and np.all(objects["state"] <= 5),
                    "Original draw list or slot identities are inconsistent")
            rgb = np.frombuffer(exact(stream, image_bytes), dtype="u1").reshape(HEIGHT, WIDTH, 4)[:, :, 2::-1]
            normal = objects[(objects["state"] == 1) & (objects["draw"] == 1)]
            visible = normal[(normal["x"] >= 0) & (normal["x"] < WIDTH)
                             & (normal["y"] >= 0) & (normal["y"] < HEIGHT)]
            speed = np.hypot(visible["vx"], visible["vy"])
            if tick in chosen:
                plates.append((rgb.copy(), tick, visible.copy()))
            metadata.append(dict(
                tick=tick, pool_rows=count, cached_count=cached, draw_chain_rows=drawn,
                active_normal_rows=len(normal), active_visible_centers=len(visible),
                dynamic_active_visible_centers=int((speed > .5).sum()), read_time_ms=(end - begin) / 1e6,
                camera_to_telemetry_end_ms=(end - camera_ns) / 1e6,
                spawn_or_despawn_count=int(((objects["state"] >= 2) & (objects["state"] <= 5)).sum()),
            ))
    actual = [m["tick"] for m in metadata]
    require(actual == sorted(set(actual)), "Duplicate or unordered projectile calibration ticks")
    result = dict(
        engineering_only=True, native_disposition=disposition["status"], registered_frames=len(EXPECTED),
        captured_physical_frames=len(actual), missing_registered_ticks=sorted(set(EXPECTED) - set(actual)),
        expected_state_6_sentinel_matches=len(actual),
        read_ms_q50_q95_q100=np.quantile([m["read_time_ms"] for m in metadata], [.5, .95, 1]).tolist() if metadata else None,
        camera_end_to_telemetry_ms_q50_q95_q100=np.quantile([m["camera_to_telemetry_end_ms"] for m in metadata],
                                                            [.5, .95, 1]).tolist() if metadata else None,
        active_visible_centers=sum(m["active_visible_centers"] for m in metadata),
        dynamic_active_visible_centers=sum(m["dynamic_active_visible_centers"] for m in metadata),
        pool_vs_cached_count_exact=sum(m["pool_rows"] == m["cached_count"] for m in metadata),
        rendered_correspondence="Unqualified. Frozen X receipt is game-clock matched, not an independent sprite or draw-tick match.",
        montage="Qualitative overlay of reported state-1 visible centers, explicit evidence only.",
        projectile_sidecar_sha256=sha(capture), frames=metadata,
    )
    montage(plates, sheet)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "output", "sheet"):
        cli.add_argument(name, type=Path)
    audit(**vars(cli.parse_args()))
