"""Run one complete disjoint original TRAIN mechanism screen."""

import sys

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


def run(host):
    record = root / "record"
    plan = load(record / "protocol.json")
    row, = (row for row in plan["lanes"] if row["host"] == host)
    if row["role"] != "train" or row["seed"] not in (21752401, 21752402):
        raise ValueError("Invalid new original mechanism screen assignment")
    for path, expected in plan["host_asset_sha256"][host].items():
        if sha(root / path) != expected:
            raise ValueError("The original mechanism identity changed")
    case = record / f"{row['seed']}-{row['arm']}"
    result = run_credit(record, row)
    write(case / "disposition.json", result)


if __name__ == "__main__":
    run(sys.argv[1])
