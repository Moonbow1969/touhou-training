"""Dispatch one preassigned original TRAIN credit on the local host."""

import shutil
import sys

from run_ordinary_movement_pairs import load, root, run_credit, sha, write


def run(expected, host):
    study=root/"record"
    path=study/"protocol.json"
    plan=load(path)
    lanes=[r for r in plan["lanes"] if r["host"]==host]
    if (sha(path)!=expected or plan["role"]!="train" or len(lanes) not in (1,2)
            or any(r["role"]!="train" or r["seed"] not in range(21770621,21770627) for r in lanes)):
        raise ValueError("Wrong native contact roster")
    for name,digest in plan["host_asset_sha256"][host].items():
        if sha(root/name)!=digest:
            raise ValueError(f"Original source changed: {name}")
    with (study/"started").open("x",encoding="ascii") as marker:
        marker.write(expected+"\n")
    for lane in lanes:
        if shutil.disk_usage(study).free < 8*1024**3:
            raise OSError("Native recorder storage reserve reached")
        folder=study/f"{lane['seed']}-{lane['arm']}"
        if folder.exists():
            raise FileExistsError("This original was already attempted")
        result=run_credit(study,lane)
        sidecar=folder/"contact-observer"
        proof={name:sha(sidecar/name) for name in ("original-contact.csv","original-contact-sensor.log","contact-sensor-exit.json")
               if (sidecar/name).is_file()}
        write(folder/"disposition.json",dict(result,contact_sidecar_sha256=proof))
        print(lane["seed"],result["status"],len(proof),flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:3])
