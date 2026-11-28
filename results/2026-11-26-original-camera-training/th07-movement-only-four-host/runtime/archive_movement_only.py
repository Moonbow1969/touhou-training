"""Package signed native comparison evidence without host credentials or game assets."""

import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from score_history import read, sha


def package(study, output):
    registration = study / "protocol.json"
    plan = read(registration)
    binding = sha(registration)
    cases = []
    with ZipFile(output, "x", ZIP_DEFLATED, compresslevel=3) as archive:
        archive.write(registration, "protocol.json")
        for entrant in plan["lanes"]:
            key = f"{entrant['seed']}-{entrant['arm']}"
            folder = study / "raw" / key
            receipt = folder / "source-transfer.json"
            proof = read(receipt)
            if proof["protocol_sha256"] != binding:
                raise ValueError(f"Unbound original source {key}")
            archive.write(receipt, f"raw/{key}/source-transfer.json")
            for filename, expected in proof["member_sha256"].items():
                relative = PurePosixPath(filename)
                if (relative.is_absolute() or ".." in relative.parts or ".private" in filename or
                        relative.suffix.lower() in (".exe", ".dat", ".so", ".key", ".pem", ".qcow2")):
                    raise ValueError(f"Unexpected member in original source {key}")
                artifact = folder / relative
                if sha(artifact) != expected:
                    raise ValueError(f"Changed native source {key}/{filename}")
                archive.write(artifact, f"raw/{key}/{filename}")
            cases.append(dict(case=key, transfer_sha256=sha(receipt), verified_members=len(proof["member_sha256"])))
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Native public archive failed CRC validation")
    manifest = {"asset": output.name, "bytes": output.stat().st_size, "sha256": sha(output),
                "registration_sha256": binding, "original_cases": cases}
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    package(args.study, args.archive)
