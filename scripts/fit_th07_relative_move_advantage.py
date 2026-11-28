"""Fit a shared relative-pixel direction value model on independently verified original branches.

The loader consumes an immutable NPZ and its separately verified, digest-bound
TRAIN admission. The admission supplies one ordered row per array anchor with
credit_id, anchor_tick, phase, original_receipt_sha256 and qualified. It must also
bind the exact NPZ, a6e1 actor, shared-randomness contract and treatment/horizon.
Raw original continuity and branch validation belong to the native verifier.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from scripts.fit_th07_focus_only import write
from scripts.th07_relative_move_advantage import (
    ADVANTAGE_SCALE_FLOOR, DIRECTIONS, FORCED_TICKS, MIXTURE_SCALE, POSE_PIXELS, SURVIVAL_HORIZON,
    RelativeMoveAdvantage, movement_logits, supervised_loss,
)
from scripts.th07_retail_fragment_intake import FRAME, PARENT, require, sha


SCHEMA="th07-verified-h160-direction-anchors-v1"
STEPS=180
BATCH=16
SEED=21773001
HEX=re.compile(r"[0-9a-f]{64}")


def read_admission(npz_path,admission_path,expected_sha256):
    require(sha(admission_path)==expected_sha256,"Original native admission changed")
    verified=json.loads(admission_path.read_bytes())
    require(verified["schema"]==SCHEMA and verified["role"]=="train" and verified["npz_sha256"]==sha(npz_path)
            and verified["parent_sha256"]==PARENT and verified["forced_native_ticks"]==FORCED_TICKS
            and verified["horizon_native_ticks"]==SURVIVAL_HORIZON and verified["rng_streams"]==2
            and verified["no_bomb_training_only"] is True
            and verified["arm_order"]==["baseline",*range(DIRECTIONS)],"Unsupported branch, action ordering, source role or original cohort")
    with np.load(npz_path,allow_pickle=False) as arrays:
        return admit_arrays(arrays,verified["anchors"],expected_sha256)


def admit_arrays(arrays,anchors,witness_sha256):
    fields={"rgb":(np.uint8,(3,*FRAME)),"root_move_logits":(np.float32,(DIRECTIONS,)),
            "credit_id":(np.int64,()),"anchor_tick":(np.int64,()),"native_arrival_xy":(np.float32,(2,)),
            "survival_ticks":(np.int16,(DIRECTIONS+1,2)),"first_contact_lead":(np.int16,(DIRECTIONS+1,2)),
            "valid":(np.bool_,(DIRECTIONS+1,2))}
    require(len(anchors)>0 and HEX.fullmatch(witness_sha256),"Original signed cohort is empty or invalid")
    for field,(dtype,axes) in fields.items():
        require(arrays[field].dtype==dtype and arrays[field].shape==(len(anchors),*axes),f"Malformed {field}")
    credit=arrays["credit_id"]
    tick=arrays["anchor_tick"]
    valid=arrays["valid"]
    life=arrays["survival_ticks"]
    contact=arrays["first_contact_lead"]
    xy=arrays["native_arrival_xy"]
    require((credit>0).all() and (tick>0).all() and len(set(zip(credit,tick,strict=True)))==len(anchors)
            and np.isfinite(arrays["root_move_logits"]).all(),"Original anchor identity, chronology or root probabilities invalid")
    require(((life[valid]>=1)&(life[valid]<=SURVIVAL_HORIZON)).all()
            and ((contact[valid]>=-1)&(contact[valid]<=SURVIVAL_HORIZON)).all(),"Original verified time-to-event exceeds its support")
    phases=[]
    kept=[]
    removed=Counter()
    for i,entry in enumerate(anchors):
        require(entry["credit_id"]==credit[i] and entry["anchor_tick"]==tick[i]
                and isinstance(entry["phase"],str) and bool(entry["phase"]) and HEX.fullmatch(entry["original_receipt_sha256"])
                and type(entry["qualified"]) is bool,"Original source verifier and array order disagree")
        if not entry["qualified"]:
            removed["native_verifier_exclusion"]+=1
        elif not valid[i,1:].all():
            removed["incomplete_nine_direction_two_rng_support"]+=1
        elif not (np.isfinite(xy[i]).all() and (xy[i]>=0).all() and (xy[i]<=POSE_PIXELS).all()):
            removed["missing_train_only_native_position"]+=1
        else:
            phases.append(entry["phase"])
            kept.append(i)
    choose=np.asarray(kept,dtype=np.int64)
    return dict(rgb=torch.from_numpy(arrays["rgb"][choose]),xy=torch.from_numpy(xy[choose]),
                parent=torch.from_numpy(arrays["root_move_logits"][choose]),
                outcomes=life[choose,1:].astype(np.float32),baseline_ticks=life[choose,0],baseline_valid=valid[choose,0],
                credit=credit[choose],tick=tick[choose],phase=np.asarray(phases),row=choose,
                admission=dict(sha256=witness_sha256,physical_anchor_rows=len(anchors),full_supported_anchors=len(choose),
                               excluded=dict(removed),known_contact_cells=int(np.sum(contact[choose,1:]>=0)),
                               credits=len(set(credit[choose])),mixed_survival_anchors=int(np.sum(np.ptp(life[choose,1:].mean(2),axis=1)>0))))


def phase_direction_prior(block,train,target):
    """Compute the leave-credit-out phase × direction table and global fallback."""
    mean_ticks=block["outcomes"].mean(axis=2)/SURVIVAL_HORIZON
    centered=mean_ticks-mean_ticks.mean(axis=1,keepdims=True)
    origins=block["credit"]
    phases=block["phase"]

    def average(group):
        return np.stack([centered[group[origins[group]==k]].mean(0) for k in np.unique(origins[group])]).mean(0)

    overall=average(train)
    fitted={}
    evidence={}
    for label in np.unique(phases[target]):
        scoped=train[phases[train]==label]
        local=len(scoped)>0 and label!="unknown"
        fitted[label]=average(scoped) if local else overall
        source=scoped if local else train
        evidence[label]=dict(scope="same phase" if local else "all training phases",
                             contributing_credits=[int(n) for n in np.unique(origins[source])], contributing_anchors=len(source))
    return np.stack([fitted[label] for label in phases[target]]),evidence


def fit(block,train,device):
    ids=block["credit"]
    support=[train[ids[train]==k] for k in np.unique(ids[train])]
    fold_seed=SEED+sum(int(ids[group[0]]) for group in support)
    torch.manual_seed(fold_seed)
    rng=np.random.default_rng(fold_seed)
    model=RelativeMoveAdvantage().to(device)
    rgb,xy=block["rgb"].to(device),block["xy"].to(device)
    mean=torch.from_numpy(block["outcomes"].mean(axis=2)/SURVIVAL_HORIZON).to(device)
    solver=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history=[]
    for step in range(1,STEPS+1):
        indices=np.array([rng.choice(support[k]) for k in rng.integers(len(support),size=BATCH)])
        loss,terms=supervised_loss(model,rgb[indices],xy[indices],mean[indices])
        solver.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        solver.step()
        if step==1 or step%60==0:
            require(torch.isfinite(loss),"Original relative model diverged")
            history.append(dict(update=step,objective=float(loss.detach()),direction=float(terms[0].detach()),
                                pose=float(terms[1].detach()),heatmap=float(terms[2].detach())))
    return model.eval(),history


def supported_diagnostic(parent_logits,estimate,ticks):
    """Exact mean replay outcome under two explicitly supported 16-tick initial mixtures."""
    base=torch.as_tensor(parent_logits,dtype=torch.float64,device="cpu")
    score=torch.as_tensor(estimate,dtype=torch.float64,device="cpu")
    outcomes=np.asarray(ticks,dtype=np.float64)
    shifted=movement_logits(base,score)
    p=base.softmax(1)
    q=shifted.softmax(1)
    values=np.einsum("ad,adr->ar",p.numpy(),outcomes)
    treatment=np.einsum("ad,adr->ar",q.numpy(),outcomes)
    logp=base.log_softmax(1)
    logq=shifted.log_softmax(1)
    kl=(q*(logq-logp)).sum(1).numpy()
    return dict(parent_value=values,proposed_value=treatment,gain=treatment-values,kl=kl)


def concordance(estimated,actual):
    i,j=np.triu_indices(DIRECTIONS,1)
    a=actual[:,i]-actual[:,j]
    p=estimated[:,i]-estimated[:,j]
    usable=a!=0
    right=((a*p>0)+.5*(p==0))[usable]
    return dict(non_tied_pairs=int(usable.sum()),value=float(right.mean()) if len(right) else None)


def evaluation(block,test,model,device):
    with torch.inference_mode():
        values,coords,_=model(block["rgb"][test].to(device))
    estimate=values.cpu().numpy()
    pose_radius=np.linalg.norm(coords.cpu().numpy()-block["xy"][test].numpy(),axis=1)
    return estimate,dict(radial_rmse_px=float(np.sqrt(np.mean(pose_radius**2))),median_px=float(np.median(pose_radius)))


def describe(estimate,root,outcomes):
    summary=supported_diagnostic(root,estimate,outcomes)
    return dict(parent_same_intervention_value=float(summary["parent_value"].mean()),candidate_value=float(summary["proposed_value"].mean()),
                gain_ticks=float(summary["gain"].mean()),gain_per_common_rng=summary["gain"].mean(0).tolist(),
                mean_kl_nats=float(summary["kl"].mean()),max_kl_nats=float(summary["kl"].max()),
                direction_concordance=concordance(estimate,outcomes.mean(2)))


def run(args):
    start=time.monotonic()
    config=read_admission(args.npz,args.admission,args.admission_sha256)
    credits=np.unique(config["credit"])
    require(len(credits)>=2 and config["admission"]["mixed_survival_anchors"]>0,"Independent test credits and physically heterogeneous actual direction outcomes are required")
    device=torch.device(args.device)
    torch.set_num_threads(2)
    args.output.mkdir()
    folds=[]
    prediction={}
    for credit in credits:
        train=np.flatnonzero(config["credit"]!=credit)
        test=np.flatnonzero(config["credit"]==credit)
        visual,curves=fit(config,train,device)
        relative,pose=evaluation(config,test,visual,device)
        prior,prior_evidence=phase_direction_prior(config,train,test)
        root=config["parent"][test].numpy()
        actual=config["outcomes"][test]
        baseline=config["baseline_ticks"][test][config["baseline_valid"][test]]
        fold=dict(held_credit=int(credit),train_credits=[int(n) for n in np.unique(config["credit"][train])],
                  anchor_count=len(test),anchor_indices=config["row"][test].tolist(),pose=pose,curves=curves,
                  phase_prior=describe(prior,root,actual),phase_prior_support=prior_evidence,visual_relative=describe(relative,root,actual),
                  free_parent_observed_mean=float(baseline.mean()) if len(baseline) else None,free_parent_observed_arms=len(baseline))
        for key,value in (("source_index",config["row"][test]),("estimate",relative),("phase_prior",prior)):
            prediction[f"{credit}_{key}"]=value
        folds.append(fold)
        print(json.dumps(fold),flush=True)
    a=np.asarray([r["visual_relative"]["gain_ticks"] for r in folds])
    b=np.asarray([r["phase_prior"]["gain_ticks"] for r in folds])
    bootstrap=np.random.default_rng(SEED).integers(0,len(a),size=(12000,len(a)))
    bounds=lambda scores:np.quantile(scores[bootstrap].mean(1),[.025,.975]).tolist()
    storage=args.output/"out-of-credit-estimates.npz"
    np.savez_compressed(storage,**prediction)
    report=dict(status="whole-credit development diagnostic only",admission=config["admission"],
                 source_npz_sha256=sha(args.npz),code_sha256=sha(Path(__file__)),folds=folds,device=str(device),
                 action_identity="native Move 0–8, elementwise standardized advantage, baseline excluded from both mixtures",
                 estimand="Empirical H160 restricted survival for observed 16-tick Move treatments and the same no-Bomb a6e1 continuation, averaged across two common physical branches",
                 phase_usage="Only the held-fold nonvisual phase × direction comparator sees phase. Native XY supervises pose during fit and is absent from inference.",
                 native_horizon=SURVIVAL_HORIZON,forced_initial_ticks=FORCED_TICKS,logit_mix_scale=MIXTURE_SCALE,standardization_floor=ADVANTAGE_SCALE_FLOOR,
                 credit_macro=dict(visual_gain_ticks=float(a.mean()),phase_prior_gain_ticks=float(b.mean()),
                       visual_gain_credit_bootstrap_95=bounds(a),phase_prior_gain_credit_bootstrap_95=bounds(b),
                       paired_visual_minus_prior_ticks=float((a-b).mean()),paired_credit_bootstrap_95=bounds(a-b)),
                 folds_archive_sha256=sha(storage),runtime_seconds=time.monotonic()-start,policy_deployments=0)
    write(args.output/"report.json",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("npz","admission","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--admission-sha256",required=True)
    cli.add_argument("--device",default="cpu")
    run(cli.parse_args())
