"""Run the single signed original training credit with an unchanged actor."""

import shutil
import sys

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


def run(expected):
    study = root / "record"
    protocol = study / "protocol.json"
    plan = load(protocol)
    if sha(protocol) != expected or plan["role"] != "train":
        raise ValueError("Original TRAIN shadow witness protocol changed")
    lane, = plan["lanes"]
    if lane["seed"] != 21770601 or lane["arm"] != "parent" or lane["role"] != "train":
        raise ValueError("Incorrect original witness lane")
    if shutil.disk_usage(study).free < 8 * 1024**3:
        raise OSError("The original training witness reached its storage reserve")
    for filename, digest in plan["host_asset_sha256"][lane["host"]].items():
        if sha(root / filename) != digest:
            raise ValueError(f"Expected qualified original asset differs: {filename}")
    case = study / f"{lane['seed']}-{lane['arm']}"
    with (study / "started").open("x", encoding="ascii") as guard:
        guard.write(expected + "\n")
    if case.exists():
        raise FileExistsError("Original witness already attempted")
    result = run_credit(study, lane)
    proof = case / "presentation-shadow/ordinary-action-deadlines.json"
    write(case / "disposition.json",
          dict(result, shadow_deadlines_sha256=sha(proof) if proof.is_file() else None))
    print(lane["seed"], result["status"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
