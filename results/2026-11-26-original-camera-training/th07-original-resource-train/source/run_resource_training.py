"""Collect signed TH07 resource TRAIN originals on one isolated CPU lane."""

import json
import shutil
import sys

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


def run(host):
    study = root / "record"
    record = study / "protocol.json"
    plan = load(record)
    eligible = [row for row in plan["lanes"] if row["host"] == host]
    if plan["role"] != "train" or len(eligible) != 3 or any(row["role"] != "train" for row in eligible):
        raise ValueError("This worker requires exactly three fresh originally enrolled TRAIN credits")
    for path, expected in plan["host_asset_sha256"][host].items():
        if sha(root / path) != expected:
            raise ValueError("The qualified original recorder or policy changed")
    with (study / "dispatch.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for row in eligible:
            if shutil.disk_usage(study).free < 8 * 1024**3:
                raise OSError("The original resource learner reached its storage reserve")
            case = study / f"{row['seed']}-{row['arm']}"
            if case.exists():
                raise FileExistsError("A TRAIN original must never be replayed to replace its outcome")
            print(json.dumps(dict(row, event="dispatch", protocol_sha256=sha(record))), file=stream)
            result = run_credit(study, row)
            sidecar = case / "resource-decisions.csv"
            result["resource_decisions_sha256"] = sha(sidecar) if sidecar.is_file() else None
            write(case / "disposition.json", result)
            print(json.dumps(dict(row, event=result["status"], resource_decisions_sha256=result["resource_decisions_sha256"])), file=stream)


if __name__ == "__main__":
    run(sys.argv[1])
