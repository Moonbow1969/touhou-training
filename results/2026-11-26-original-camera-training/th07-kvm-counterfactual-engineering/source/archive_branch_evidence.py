"""Package original branch recordings without VM media or management material."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


BRANCH_ROOT = (
    "accepted-original-menu.json", "accepted-bomb-pilot.json", "accepted-bomb-spend-pilot.json",
    "configured-branch.png", "first-anchor.txt", "second-anchor.txt", "anchor-original-state.txt",
    "original-save.jsonl", "original-restore.jsonl", "paused-after-branch.jsonl",
    "original-branch-proof.json", "bomb-branch-engineering-result.json", "bomb-spend-branch-engineering-result.json",
)
BRANCH_ARM = (
    "applied.csv", "archive.sealed", "branch-anchor-camera.bin", "branch-anchor-frame.json",
    "branch-controller.log", "branch-original-gray.bin", "branch-original-ledger.ndjson",
    "events.bin", "native-cutoff.csv", "native-input.csv", "observer-distribution.csv",
)
BRANCH_PILOT = (
    "anchor-original-state.txt", "hold-anchor.txt", "cast-anchor.txt", "hold-resume.jsonl", "cast-resume.jsonl",
    "original-save.jsonl", "original-restore.jsonl", "paused-after-branch.jsonl",
)
COLD_ARM = (
    "applied.csv", "archive.sealed", "configured-practice.png", "controls.csv", "events.bin",
    "finished-game.json", "lingering-cold-original-menu.json", "native-cutoff.csv", "native-input.csv",
    "next-original-gray.npy", "observer-distribution.csv", "recorded-prefix-trace.npz", "spell-phase.csv",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def branch_files(root):
    branch = Path("th07-qemu-branch-engineering")
    cold = Path("th07-original-prefix-repeatability")
    files = [branch / name for name in BRANCH_ROOT]
    files.extend(branch / arm / name for arm in ("first", "second") for name in BRANCH_ARM)
    for pilot in ("bomb-pilot", "bomb-spend-pilot"):
        files.extend(branch / pilot / name for name in BRANCH_PILOT)
        files.extend(branch / pilot / arm / name for arm in ("hold", "cast") for name in BRANCH_ARM)
    files.extend(cold / name for name in ("registration.json", "repeatability-results.json", "id3-prefix.npy", "sub38-prefix.npy"))
    for arm in ("id3-1", "id3-2", "sub38-1", "sub38-2"):
        files.extend(cold / "raw" / arm / name for name in COLD_ARM if (root / cold / "raw" / arm / name).is_file())
    return sorted(files)


def archive(root, output, manifest):
    sources = branch_files(root)
    with ZipFile(output, "x", compression=ZIP_DEFLATED, compresslevel=6) as zip_file:
        for relative in sources:
            path = root / relative
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Source is missing or is a symbolic link: {relative}")
            zip_file.write(path, relative.as_posix())
    rows = [{"path": path.as_posix(), "bytes": (root / path).stat().st_size, "sha256": sha(root / path)} for path in sources]
    with ZipFile(output) as zip_file:
        for row in rows:
            if hashlib.sha256(zip_file.read(row["path"])).hexdigest() != row["sha256"]:
                raise ValueError(f"Packed original evidence changed: {row['path']}")
    document = {"archive_name": output.name, "archive_bytes": output.stat().st_size, "archive_sha256": sha(output), "files": rows}
    manifest.write_text(json.dumps(document, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    arguments = parser.parse_args()
    archive(arguments.root, arguments.output, arguments.manifest)
