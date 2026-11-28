"""Reproduce the supplemental A165 score using the frozen strict eight-credit ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import pack_th07_relative_move_cohort as pack
from scripts.fit_th07_relative_move_advantage import describe, describe_native_branches
from scripts.th07_adaptive_route_admission import add_adaptive_roster
from scripts.th07_relative_move_advantage import MIXTURE_SCALE, RelativeMoveAdvantage, movement_logits
from scripts.th07_relative_move_diagnostics import potentials


def score(args):
    seed=21772165
    ledger=pack.load(args.fit/"fit-first-eight-ledger.json")
    assert ledger["state"]=="fit-complete" and len(ledger["ordered_physical_credits"])==8
    assert seed not in ledger["ordered_physical_credits"] and args.raw.name==str(seed)
    assert pack.sha(args.fit/"report.json")==ledger["report_sha256"]
    assert pack.sha(args.fit/"admission.json")==ledger["admission_sha256"]
    checkpoint=args.fit/"out-of-credit-checkpoints.pt"
    assert pack.sha(checkpoint)==ledger["model_checkpoints_sha256"]
    torch.set_num_threads(1)
    weights=torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert set(weights)==set(ledger["ordered_physical_credits"])
    assert pack.sha(args.initial_plan)==pack.PLAN_SHA and pack.sha(args.parent)==pack.PARENT
    roster=pack.load(args.initial_plan)
    add_adaptive_roster(roster,args.adaptive_plan,pack.PLAN_SHA)
    parent_actor=torch.jit.load(str(args.parent),map_location="cpu").eval()
    data,source=pack.intake(args.raw,roster,parent_actor)
    assert source["qualified"] and data["valid"].all()
    pixels=torch.from_numpy(data["rgb"].copy())[None].float()/255
    network=RelativeMoveAdvantage().eval()
    forecasts=[]
    with torch.inference_mode():
        for held_credit,state in sorted(weights.items()):
            network.load_state_dict(state,strict=True)
            raw_advantage,_,_=network(pixels)
            forecasts.append(dict(held_credit=held_credit,raw_advantage=raw_advantage[0].numpy().tolist()))
    raw=np.array([row["raw_advantage"] for row in forecasts]).mean(0,keepdims=True)
    native,strong=describe_native_branches(seed,source["anchor_tick"],data["survival_ticks"],
                                           data["first_contact_lead"],data["valid"])
    parent=data["root_move_logits"][None]
    direction=data["survival_ticks"][None,1:]
    free=data["survival_ticks"][None,0]
    free_valid=data["valid"][None,0]
    comparison=describe(raw,parent,direction,strong[None],free,free_valid)
    measured={str(h):potentials(direction,free,free_valid,h) for h in (64,160)}
    probabilities=movement_logits(torch.from_numpy(parent).double(),torch.from_numpy(raw).double()).softmax(1)
    outcome=dict(credit_id=seed,source=source,frozen_fit_report_sha256=ledger["report_sha256"],
                 exact_n8_weights_sha256=ledger["model_checkpoints_sha256"],
                 training_order=ledger["ordered_physical_credits"],n8_gate_unchanged=ledger["initial_eight_credit_point_gate"],
                 ensemble="Equal-weight average of the eight raw advantage vectors. Standardize the averaged vector once before adding 0.25 times it to frozen native parent logits.",
                 mixture_scale=MIXTURE_SCALE,gradient_updates=0,used_for_model_selection=False,
                 reporting_scope="A165 outcomes were already known when this separate engineering check was requested. One-original estimate only.",
                 policy_deployments=0,raw_fold_forecasts=forecasts,average_raw_advantage=raw[0].tolist(),
                 supported_direction_probabilities=probabilities[0].numpy().tolist(),
                 measured_native_values=native,estimate=comparison,best_measured_direction_and_free=measured)
    with args.output.open("xb") as stream:
        stream.write((json.dumps(outcome,indent=2)+"\n").encode())
    print(json.dumps({h:dict(score=comparison["supported_by_horizon"][h],empirical=measured[h]) for h in measured}),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("fit","raw","parent","initial-plan","adaptive-plan","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    score(cli.parse_args())
