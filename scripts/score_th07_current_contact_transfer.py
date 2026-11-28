"""Evaluate one frozen G1 current-contact head on a disjoint complete legacy-camera cohort."""

import argparse
import json
from pathlib import Path

import torch

from scripts.fit_th07_current_contact import ARMS, TRAIN_SEEDS, aggregate, architectures, load, physical, predict, score
from scripts.fit_th07_focus_only import write
from scripts.th07_retail_fragment_intake import PARENT, require, sha


CORRECTED = tuple(range(21770633,21770639))


def transfer_bank(path, protocol_digest, joined_digest, actor):
    protocol = path/"protocol.json"
    summary = path/"joint-summary.json"
    require(sha(protocol)==protocol_digest and sha(summary)==joined_digest,"Wrong corrected-original enrollment or seal")
    plan,joined = load(protocol),load(summary)
    require(joined["registration_sha256"]==protocol_digest and plan["role"]=="train" and plan["actor_sha256"]==PARENT,
            "Corrected source was not a legacy-parent TRAIN Game Start")
    original = {r["seed"]:r for r in joined["originals"]}
    seeds = [r["seed"] for r in plan["lanes"]]
    require(len(seeds)==len(set(seeds)) and set(seeds)==set(original) and set(seeds)<=set(CORRECTED),
            "Unenrolled, duplicate or unsealed corrected source")
    results = []
    for lane in plan["lanes"]:
        values = path/"scores"/str(lane["seed"])/"contact.json"
        results.append(physical(path,lane,protocol_digest,load(values),actor,original[lane["seed"]]))
    return results


def run(args):
    require(sha(args.parent)==PARENT and sha(args.initial_report)==args.initial_report_sha256,
            "The original frozen G1 inputs changed")
    fit = load(args.initial_report)
    require(fit["artifact_sha256"]==sha(args.artifact) and tuple(fit["protocol"]["primary_seeds"])==TRAIN_SEEDS,
            "Current contact diagnostic weights did not come from the six enrolled originals")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    actor = torch.jit.load(str(args.parent),map_location="cpu").eval()
    data = [r for study,protocol,summary in args.bank for r in transfer_bank(Path(study),protocol,summary,actor)]
    require(tuple(sorted(row["seed"] for row in data))==CORRECTED, "All six corrected sources must seal together")
    weights = torch.load(args.artifact,map_location="cpu",weights_only=True)
    models = {}
    for arm in ARMS:
        frozen = weights[arm]
        threshold = fit["models"][arm]["final_gate_from_six_credit_out"]
        require(frozen["threshold"]==threshold["threshold"] and set(threshold["calibration_original_ids"])==set(TRAIN_SEEDS),
                "The independent cohort affected the chosen threshold")
        head = architectures(arm).to(device)
        head.load_state_dict(frozen["module"])
        model = dict(model=head.eval(),center=frozen["center"].to(device),scale=frozen["scale"].to(device))
        scored = [score(row,predict(model,row,arm,device),threshold) for row in data]
        models[arm] = dict(rows=scored,summary=aggregate(scored))
    result = dict(role="fixed-weight transfer on separate original TRAIN games",source_originals=[r["proof"] for r in data],
                  source_registrations=[b[1] for b in args.bank],source_summary_sha256=[b[2] for b in args.bank],
                  original_g1_report_sha256=args.initial_report_sha256,policy_readout_sha256=fit["artifact_sha256"],
                  models=models,new_training_updates=0,actor_deployments=0)
    write(args.output,result)
    print(json.dumps({arm:x["summary"] for arm,x in models.items()}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("parent","artifact","initial-report","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--initial-report-sha256",required=True)
    parser.add_argument("--bank",nargs=3,action="append",required=True,metavar=("STUDY","PROTOCOL_SHA256","SUMMARY_SHA256"))
    parser.add_argument("--device",default="cpu")
    run(parser.parse_args())
