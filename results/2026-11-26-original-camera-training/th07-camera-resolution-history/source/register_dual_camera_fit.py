"""Register the first four prospectively collected dual-resolution TRAIN sources."""

import argparse
import hashlib
import json
from pathlib import Path
import time


SOURCE_PROTOCOL = "6f18a58d63b4943ea08653c2fabe9e0c3cce90c02c67e6da56f632a6a9679454"
ROSTER = (1, 2, 11, 12)
FILES = ("gray.raw.gz", "gray-192.raw.gz", "training-labels.npz")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(source, output, *, wait=False, all_eight=False):
    protocol = source / "protocol.json"
    if digest(protocol) != SOURCE_PROTOCOL:
        raise ValueError("The prospectively recorded original replay plan changed")
    expected = {row["id"]: row for row in json.loads(protocol.read_bytes())["roles"]}
    members = tuple(sorted(expected)) if all_eight else ROSTER
    if all_eight and members != (1, 2, 3, 9, 11, 12, 13, 14):
        raise ValueError("Unexpected full original author roster")
    cases = [source / "stages" / f"{number:02d}-s1/source-audit.json" for number in members]
    if wait:
        deadline = time.monotonic() + 45 * 60
        while not all(path.is_file() for path in cases):
            if time.monotonic() >= deadline:
                raise TimeoutError("The four independent TRAIN recordings did not seal")
            time.sleep(12)
    rows = []
    for number, receipt in zip(members, cases, strict=True):
        replay = expected[number]
        audit = json.loads(receipt.read_bytes())
        if not audit["admitted"] or audit["role"] != "train" or audit["source_stage"] != 1 or audit["protocol_sha256"] != SOURCE_PROTOCOL:
            raise ValueError("A source was not independently admitted for TRAIN Stage 1")
        if audit["author"] != replay["author"] or audit["source_sha256"] != replay["original_sha256"]:
            raise ValueError("Original replay changed from its enrolled source")
        members = {name: audit["files_sha256"][name] for name in FILES}
        if any(digest(receipt.parent / name) != value for name, value in members.items()):
            raise ValueError("An original paired camera file changed before training")
        rows.append(dict(author=audit["author"], role="train", stage=1, receipt_sha256=digest(receipt),
                         native_windows=audit["complete_five_frame_four_action_rows"],
                         path=receipt.parent.relative_to(source).as_posix(), file_sha256=members))
    with output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(dict(role="train", source_protocol_sha256=SOURCE_PROTOCOL, rows=rows), file, indent=2)
        file.write("\n")
    print(digest(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--all-eight", action="store_true")
    args = parser.parse_args()
    run(args.source, args.output, wait=args.wait, all_eight=args.all_eight)
