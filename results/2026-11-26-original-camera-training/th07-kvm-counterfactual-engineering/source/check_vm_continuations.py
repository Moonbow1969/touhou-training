"""Validate two physical TH07 continuations from one saved virtual-machine point."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np

from scripts.th07_retail_fragment_intake import OBSERVER, require, sha, slot_words, table


def load_arm(root, name, anchor, horizon):
    folder = root / name
    raw = [json.loads(line) for line in (folder / "branch-original-ledger.ndjson").read_text().splitlines()]
    receipt = run_path(str(OBSERVER / "record_proof.py"))["verify_archive"](folder)
    require(len(raw) >= anchor + horizon + 1 and raw[-1]["kind"] == 4
            and raw[anchor]["sequence"] == anchor and raw[-1]["sequence"] == anchor + horizon,
            "The original continuation did not return a real requested next camera")
    current = raw[anchor:]
    frames = (folder / "branch-original-gray.bin").read_bytes()
    require(len(frames) == len(raw) * 112 * 96, "Original guest camera stream length changed")
    native, applied = (table(folder / file) for file in ("native-input.csv", "applied.csv"))
    _, words = slot_words(folder, native, "practice")
    expected = [row["requested"] for row in current[:-1]]
    require(np.array_equal(applied["requested_word"][anchor:], expected), "The learned-prefix fixture changed at the native action boundary")
    ticks = [row["native_tick"] for row in current]
    exact = sum(all(words[1].get(tick) == wanted for tick in range(start + 1, end + 1)) and end - start == 4
                for start, end, wanted in zip(ticks[:-1], ticks[1:], expected, strict=True))
    reboot_marker = json.loads((folder / "branch-anchor-frame.json").read_text())
    require(reboot_marker["sequence"] == anchor and reboot_marker["camera_sha256"] == sha(folder / "branch-anchor-camera.bin"),
            "Frozen checkpoint camera does not match what the original actor saw")
    return dict(original_native_ticks=int(ticks[-1]-ticks[0]), exact_four_tick_continuation_windows=exact,
                expected_native_windows=horizon, exact_anchor_original_sha256=reboot_marker["camera_sha256"],
                native_clock_first=ticks[0], native_clock_end=ticks[-1], original_native_journal_sha256=receipt["journal_sha256"],
                original_camera_array_sha256=sha(folder / "branch-original-gray.bin")), current


def compare(root):
    menu_path = root / "accepted-original-menu.json"
    menu = json.loads(menu_path.read_bytes())
    require(menu["configured_original_png_sha256"] == sha(root / "configured-branch.png"), "Actual original selected menu changed")
    anchor, horizon = menu["anchor_sampled_action"], menu["continuation_decisions"]
    a, x = load_arm(root, "first", anchor, horizon)
    b, y = load_arm(root, "second", anchor, horizon)
    require((root / "first-anchor.txt").read_bytes() == (root / "second-anchor.txt").read_bytes(), "The recorded QEMU anchor changed after restore")
    flags = [tuple(row.get(k) for k in ("native_tick", "native_word", "spares", "bombs", "camera_sha256")) for row in x]
    match = [tuple(row.get(k) for k in ("native_tick", "native_word", "spares", "bombs", "camera_sha256")) for row in y]
    equal = sum(i == j for i, j in zip(flags, match, strict=True))
    result = dict(role="engineering", original_menu_sha256=sha(menu_path), starts_from_same_saved_original_guest=True,
                  save=json.loads((root / "original-save.jsonl").read_text().splitlines()[0]),
                  restore=json.loads((root / "original-restore.jsonl").read_text().splitlines()[0]),
                  arms=dict(first=a, second=b), matched_original_state_frames=equal,
                  original_state_frames_total=len(flags),
                  qualifies_identical_continuation=(equal == len(flags) and
                    all(arm["exact_four_tick_continuation_windows"] == horizon for arm in (a,b))),
                  scope="One same-action engineering anchor. No different Bomb treatment was assigned and the study is outside policy fitting and held gameplay claims.")
    (root / "original-branch-proof.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("study", type=Path)
    compare(args.parse_args().study)
