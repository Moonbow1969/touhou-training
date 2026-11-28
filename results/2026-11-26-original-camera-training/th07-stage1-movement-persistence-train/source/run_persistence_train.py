"""Gather independent on-policy TH07 Normal credits for a locomotion PPO update."""

import json
import shutil

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


def run():
    study = root / "record"
    registration = study / "protocol.json"
    plan = load(registration)
    if plan["role"] != "train" or [row["seed"] for row in plan["lanes"]] != list(range(21752001, 21752007)):
        raise ValueError("Expected a new TRAIN-only original roster")
    if any(sha(root / name) != required for name, required in plan["assets"].items()):
        raise ValueError("The bounded on-policy original runtime changed")
    with (study / "dispatch.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
        for row in plan["lanes"]:
            if row["role"] != "train" or row["sha256"] != plan["policy_sha256"]:
                raise ValueError("A new TRAIN row changed")
            if shutil.disk_usage(study).free < 8 * 1024**3:
                raise OSError("The on-policy original fell below the disk reserve")
            folder = study / f"{row['seed']}-{row['arm']}"
            if folder.exists():
                raise FileExistsError("An enrolled TRAIN credit must never be repeated")
            print(json.dumps(dict(row, event="dispatch", protocol_sha256=sha(registration))), file=ledger)
            result = run_credit(study, row)
            write(folder / "disposition.json", result)
            print(json.dumps(dict(row, event=result["status"], actual_gameplay=result["actual_gameplay"])), file=ledger)


if __name__ == "__main__":
    run()
