"""Retain the immutable original sources for each physical movement study host."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def archive(root, host, label):
    protocol = root / "protocol.json"
    rows = [row for row in load(protocol)["lanes"] if row["host"] == host]
    if len(rows) != 4:
        raise ValueError("Original host roster changed")
    files = {"protocol.json": protocol}
    for row in rows:
        name = f"{row['seed']}-{row['arm']}"
        case = root / "raw" / name
        transfer = load(case / "source-transfer.json")
        source = load(case / "disposition.json")
        if any(source[key] != row[key] for key in ("seed", "arm", "sha256", "host")):
            raise ValueError(f"Unregistered actual original: {name}")
        if transfer.get("seed") not in (None, row["seed"]):
            raise ValueError(f"Wrong transfer: {name}")
        native_trace_files = [path for path in case.iterdir() if path.is_file() and not path.is_symlink()]
        if source["status"] == "verified":
            verified = case / "verified.json"
            if sha(verified) != source["verified_sha256"]:
                raise ValueError(f"The original verifier changed: {name}")
            report = load(verified)
            for file, expected in report["artifacts_sha256"].items():
                if not (case / file).is_file() or sha(case / file) != expected:
                    raise ValueError(f"Original source failed checksum: {name}/{file}")
        files.update({f"{name}/{path.name}": path for path in native_trace_files})
    out = root / f"th07-normal-original-{label}-{host}.zip"
    manifest = []
    with ZipFile(out, "x", compression=ZIP_DEFLATED, compresslevel=4) as output:
        for key, source in sorted(files.items()):
            output.write(source, key)
            manifest.append(dict(path=key, bytes=source.stat().st_size, sha256=sha(source)))
    with ZipFile(out) as result:
        for entry in manifest:
            with result.open(entry["path"]) as recorded:
                if hashlib.file_digest(recorded, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError(f"Compressed original source changed: {entry['path']}")
    record = dict(host=host, archive=out.name, bytes=out.stat().st_size, sha256=sha(out), originals=len(rows), files=manifest)
    with (root / f"{host}-raw-manifest.json").open("x", encoding="utf-8", newline="\n") as document:
        document.write(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: record[key] for key in ("host", "archive", "bytes", "sha256", "originals")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("host", choices=("accelerator", "endeavor"))
    cli.add_argument("--label", choices=("movement-sft", "movement-persistence", "locomotion-ppo", "parent-locomotion-ppo"), default="movement-sft")
    args = cli.parse_args()
    archive(args.root, args.host, args.label)
