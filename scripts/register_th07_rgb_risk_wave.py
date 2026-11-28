"""Freeze the prospectively scheduled first-block and full TRAIN RGB96 risk rosters."""

import argparse
import json
from pathlib import Path
import time

from scripts.fit_th07_contact_rgb_ladder import load
from scripts.fit_th07_focus_only import write
from scripts.fit_th07_live_rgb_contact_risk import NORMALIZED_WAVE
from scripts.th07_retail_fragment_intake import PARENT, require, sha


ENGINEERING="c714746a441a20a4ee1dbc2769a6d6757b4c94a606f6f0afdf7365658b223696"
WAVE="th07-two-host-rgb96-train"
SCHEDULE={"momentum":(21771251,21771252,21771253,21771254),
          "entropy":(21771351,21771352,21771353,21771354)}


def plan(source,engine,mode):
    study=source/WAVE
    require(sha(engine)==ENGINEERING and sha(study/"protocol.json")==NORMALIZED_WAVE,"Fixed original TRAIN registry differs")
    earlier=load(engine)["cases"]
    require([(row["seed"],row["risk_role"]) for row in earlier]==[(21771241,"diagnostic"),(21771242,"train")],"Earlier engineering roles differ")
    announced=load(study/"protocol.json")["lanes"]
    observed={host:tuple(row["seed"] for row in announced if row["host"]==host and row["role"]=="train" and row["sha256"]==PARENT)
              for host in SCHEDULE}
    require(observed==SCHEDULE,"Original color slots or scheduled hosts differ")
    due={seed:host for host,seeds in SCHEDULE.items() for seed in (seeds[:2] if mode=="first-block" else seeds)}
    return study,earlier,due


def collect(study,earlier,due):
    cases=list(earlier)
    closed=[]
    pending=[]
    for seed,host in sorted(due.items()):
        case=f"{seed}-parent"
        normalized=study/"normalized"/case
        path=normalized/"admission.json"
        if not path.is_file():
            pending.append(seed)
            continue
        receipt=load(path)
        require((receipt["seed"],receipt["host"],receipt["role"],receipt["protocol_sha256"])==(seed,host,"train",NORMALIZED_WAVE),
                "Playable endpoint disagrees with original predispatch enrollment")
        digest=sha(path)
        closed.append(dict(seed=seed,host=host,native_qualified=bool(receipt["eligible"]),source_admission_sha256=digest,
                           native_outcome=receipt.get("native_outcome"),technical_details=receipt.get("color_check_error"),
                           sampled_original_actions=receipt.get("physical_counts",{}).get("sampled")))
        if not receipt["eligible"]:
            continue
        transfer=study/"raw"/case/"source-transfer.json"
        archive=study/"source-bundles"/f"{case}.tar.zst"
        require(receipt["source_sha256"]==sha(transfer),"The original transfer receipt was superseded")
        cases.append(dict(seed=seed,risk_role="train",study=WAVE,normalized_wave=True,protocol_sha256=NORMALIZED_WAVE,
                          archive_sha256=sha(archive),physical_sha256=digest,color_sha256=sha(normalized/"color-qualification.json"),
                          transfer_sha256=sha(transfer)))
    return cases,closed,pending


def run(args):
    study,earlier,due=plan(args.source_root,args.engineering_roster,args.block)
    until=time.monotonic()+args.wait_seconds
    previous=None
    while True:
        cases,closed,pending=collect(study,earlier,due)
        if pending!=previous:
            print(json.dumps(dict(scheduled_block=args.block,closed=len(closed),total=len(due),pending=pending)),flush=True)
            previous=pending
        if not pending:
            break
        if time.monotonic()>=until:
            return 3
        time.sleep(min(12,max(.1,until-time.monotonic())))
    n=sum(row["risk_role"]=="train" for row in cases)
    manifest=dict(protocol="All prospectively assigned slots in the stated host block first reach an immutable disposition. Include every technically qualified TRAIN original in that block and original 242. Original 241 remains external-only. The final block uses all eight original dispositions.",
                  block=args.block,qualified_train_origins=n,enrollment_wave_sha256=NORMALIZED_WAVE,
                  earlier_engineering_roster_sha256=ENGINEERING,physical_dispositions=closed,cases=cases,
                  eligible_for_grouped_fit=n>=4,waiting_for=None)
    write(args.output,manifest)
    print(json.dumps(dict(roster_sha256=sha(args.output),train_origins=n,released_for_fit=n>=4)),flush=True)
    return 0 if n>=4 else 4


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,required=True)
    parser.add_argument("--engineering-roster",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--block",choices=("first-block","full"),required=True)
    parser.add_argument("--wait-seconds",type=int,default=0)
    raise SystemExit(run(parser.parse_args()))
