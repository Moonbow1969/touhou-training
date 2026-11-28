"""Run the single signed original training credit with an unchanged actor."""

import shutil
import sys

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


def run(expected, host):
    study = root / "record"
    protocol = study / "protocol.json"
    plan = load(protocol)
    if sha(protocol) != expected or plan["role"] != "train":
        raise ValueError("Original TRAIN shadow witness protocol changed")
    lanes = [lane for lane in plan["lanes"] if lane["host"] == host]
    if len(lanes) not in (1,2) or any(lane["seed"] not in range(21770631,21770637) or lane["physical_cpu_ids"] != [10,12,14]
                                     or lane["arm"] != "parent" or lane["role"] != "train" for lane in lanes):
        raise ValueError("Incorrect original witness lane")
    for filename, digest in plan["host_asset_sha256"][host].items():
        if sha(root / filename) != digest:
            raise ValueError(f"Expected qualified original asset differs: {filename}")
    with (study / "started").open("x", encoding="ascii") as guard:
        guard.write(expected + "\n")
    for lane in lanes:
        if shutil.disk_usage(study).free < 8 * 1024**3:
            raise OSError("The original training witness reached its storage reserve")
        case = study / f"{lane['seed']}-{lane['arm']}"
        if case.exists():
            raise FileExistsError("Original witness already attempted")
        result = run_credit(study, lane)
        proof = case / "presentation-shadow/ordinary-action-deadlines.json"
        write(case / "disposition.json",
              dict(result,contact_sidecar_sha256={n:sha(case/"contact-observer"/n) for n in ("original-contact.csv","original-contact-sensor.log","contact-sensor-exit.json") if (case/"contact-observer"/n).is_file()},shadow_deadlines_sha256=sha(proof) if proof.is_file() else None))
        print(lane["seed"], result["status"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv)==3 else "accelerator")
