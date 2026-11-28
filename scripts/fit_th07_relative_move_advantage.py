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
from scripts.th07_adaptive_route_admission import (
    ADAPTIVE_PLAN_SHA, ENDEAVOR_ORDER_SHA, ENDEAVOR_SCHEDULING_SHA, ENDEAVOR_SOURCE_AUTHORITY,
    OUTCOME_AMENDMENT_SHA,
)
from scripts.th07_relative_move_advantage import (
    ADVANTAGE_SCALE_FLOOR, DIRECTIONS, FORCED_TICKS, MIXTURE_SCALE, POSE_PIXELS, SURVIVAL_HORIZON,
    RelativeMoveAdvantage, movement_logits, supervised_loss,
)
from scripts.th07_relative_move_diagnostics import (
    NATIVE_CLOCKS, clock_priors, frozen_horizontal_pose, per_anchor_rank, permutation_checks, potentials,
)
from scripts.th07_retail_fragment_intake import FRAME, PARENT, require, sha


SCHEMA="th07-verified-h160-direction-anchors-v1"
STEPS=180
BATCH=16
SEED=21773001
HEX=re.compile(r"[0-9a-f]{64}")
EARLY_CONTACT_TICKS=4
TIED_CALIBRATION_WEIGHT=.2
INITIAL_CREDITS=set(range(21772121,21772129))


def read_admission(npz_path,admission_path,expected_sha256):
    require(sha(admission_path)==expected_sha256,"Original native admission changed")
    verified=json.loads(admission_path.read_bytes())
    require(verified["schema"]==SCHEMA and verified["role"]=="train" and verified["npz_sha256"]==sha(npz_path)
            and verified["parent_sha256"]==PARENT and verified["forced_native_ticks"]==FORCED_TICKS
            and verified["horizon_native_ticks"]==SURVIVAL_HORIZON and verified["rng_streams"]==2
            and verified["no_bomb_training_only"] is True
            and verified["arm_order"]==["baseline",*range(DIRECTIONS)],"Unsupported branch, action ordering, source role or original cohort")
    with np.load(npz_path,allow_pickle=False) as arrays:
        admitted=admit_arrays(arrays,verified["anchors"],expected_sha256)
    void=verified.get("unanchored_physical_sources",[])
    excluded=verified.get("excluded_physical_sources",[])
    outside=void+excluded
    void_credits={item["credit_id"] for item in outside}
    require(len(void_credits)==len(outside) and void_credits.isdisjoint(admitted["all_credit_ids"])
            and all(item["policy_label_rows"]==0 for item in outside),"Technically excluded original leaked into fitted anchor rows")
    admitted["unanchored_physical_sources"]=void
    admitted["excluded_physical_sources"]=excluded
    admitted["all_credit_ids"].update(void_credits)
    if "adaptive_scientific_plan_sha256" in verified:
        require(verified["adaptive_scientific_plan_sha256"]==ADAPTIVE_PLAN_SHA,"Unknown adaptive acquisition")
        selected=0
        for row,entry in zip(admitted["quality_rows"],verified["anchors"],strict=True):
            if "anchor_window" not in entry:
                row["anchor_selection"]="fixed-clock"
                continue
            low,high=entry["anchor_window"]
            tick=entry["anchor_tick"]
            require(entry["anchor_selection"]=="first-stable-in-window"
                    and entry["adaptive_scientific_plan_sha256"]==ADAPTIVE_PLAN_SHA
                    and low<=tick<=high and (tick-low)%4==0
                    and entry["candidate_count"]==1+(tick-low)//4 and HEX.fullmatch(entry["candidate_log_sha256"]),
                    "Adaptive timing proof is inconsistent with the literal fitted clock")
            row.update({key:entry[key] for key in ("anchor_selection","anchor_window","candidate_count","candidate_log_sha256")})
            selected+=1
        counts={"fixed":len(verified["anchors"])-selected,"adaptive":selected}
        require(counts==verified["source_timing_counts"],"Fitted timing metadata does not match the admitted rows")
        admitted["admission"]["source_timing_counts"]=counts
    if "endeavor_outcome_mode" in verified:
        mode=verified["endeavor_outcome_mode"]
        require(mode in ("strict-state","outcome-only-sensitivity")
                and verified["outcome_amendment_sha256"]==OUTCOME_AMENDMENT_SHA
                and verified["adaptive_scientific_plan_sha256"]==ADAPTIVE_PLAN_SHA,
                "Unknown Endeavor state or outcome admission mode")
        counts={"strict":0,"outcome-only-sensitivity":0}
        for row,entry in zip(admitted["quality_rows"],verified["anchors"],strict=True):
            kind=entry.get("state_evidence")
            if kind is None:
                continue
            gaps=entry["unknown_pose_ticks_by_arm"]
            require(kind in counts and entry["outcome_exact"] is True
                    and entry["outcome_amendment_sha256"]==OUTCOME_AMENDMENT_SHA
                    and entry["state_complete"] is (kind=="strict") and bool(gaps) is (kind!="strict")
                    and (entry["state_complete"] or mode=="outcome-only-sensitivity")
                    and all(t>entry["anchor_tick"] for ticks in gaps.values() for t in ticks),
                    "Unknown suffix state may only enter the explicit outcome sensitivity")
            row.update(state_evidence=kind,state_complete=entry["state_complete"],outcome_exact=True,
                       unknown_pose_ticks_by_arm=gaps)
            if "order_amendment_sha256" in entry:
                order=ENDEAVOR_SOURCE_AUTHORITY[entry["credit_id"]]["order"]
                approved=[verified.get(name) for name in ("endeavor_order_amendment_sha256","endeavor_scheduling_amendment_sha256")]
                require(entry["order_amendment_sha256"]==order and order in (ENDEAVOR_ORDER_SHA,ENDEAVOR_SCHEDULING_SHA) and order in approved
                        and entry["early_duplicate_executed"] is entry["early_duplicate_passed"] is True
                        and entry["physical_arms_recorded_in_order"]==21 and HEX.fullmatch(entry["early_duplicate_sha256"]),
                        "Missing prospectively ordered exact free/fixed physical pair")
                row.update(early_duplicate_sha256=entry["early_duplicate_sha256"],early_duplicate_passed=True)
            counts[kind]+=1
        require(counts["strict"]==verified["complete_state_adaptive_endeavor"]
                and counts["outcome-only-sensitivity"]==verified["outcome_only_adaptive_endeavor"],
                "Endeavor completeness evidence does not match the signed array")
        admitted["admission"]["endeavor_outcome_mode"]=mode
        admitted["admission"]["endeavor_state_evidence_counts"]=counts
        admitted["admission"]["unknown_suffix_pose_used_for_supervision"]=False
    return admitted


def describe_native_branches(credit,tick,life,contact,valid):
    is_contact=contact>=1
    valid_endpoint=(is_contact & (contact==life) & (life<=SURVIVAL_HORIZON)) | ((contact==-1) & (life==SURVIVAL_HORIZON))
    require(np.all(~valid | valid_endpoint),f"Credit {credit} tick {tick} has a confirmed endpoint inconsistent with contact or full censoring")
    status=np.full(valid.shape,"unverified",dtype="<U16")
    status[valid&is_contact]="contact"
    status[valid&(contact==-1)]="right-censored"
    unavailable=~valid[1:].all(1)
    rng_conflict=~unavailable & (is_contact[1:,0]!=is_contact[1:,1])
    early=valid[1:] & is_contact[1:] & (contact[1:]<=EARLY_CONTACT_TICKS)
    full=bool(valid[1:].all())
    mean_life=life[1:].mean(1)
    tied=bool(full and np.all(mean_life==mean_life[0]))
    strong=~(unavailable | rng_conflict | early.any(1))
    if tied:
        strong[:]=False
    summary=dict(arm_order=["baseline",*range(DIRECTIONS)],rng_order=[0,1],
                 observed_survival_ticks=life.tolist(),observed_first_contact_lead=contact.tolist(),
                 independently_valid=valid.tolist(),verified_status=status.tolist(),
                 verified_contact_within_64=(valid&is_contact&(contact<=64)).tolist(),
                 rng_contact_censor_conflict_directions=np.flatnonzero(rng_conflict).tolist(),
                 early_contact_directions=np.flatnonzero(early.any(1)).tolist(),
                 early_unavoidable_by_rng=early.all(0).tolist(),
                 direction_mean_all_nine_tied=tied,direction_rank_strong=strong.tolist(),
                 whole_anchor_strong=bool(full and strong.all()),calibration_weight=TIED_CALIBRATION_WEIGHT if tied else 1.)
    return summary,strong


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
    strength=[]
    weights=[]
    quality_rows=[]
    removed=Counter()
    for i,entry in enumerate(anchors):
        require(entry["credit_id"]==credit[i] and entry["anchor_tick"]==tick[i]
                and isinstance(entry["phase"],str) and bool(entry["phase"]) and HEX.fullmatch(entry["original_receipt_sha256"])
                and type(entry["qualified"]) is bool,"Original source verifier and array order disagree")
        native,strong=describe_native_branches(int(credit[i]),int(tick[i]),life[i],contact[i],valid[i])
        if not entry["qualified"]:
            reason="native_verifier_exclusion"
        elif not valid[i,1:].all():
            reason="incomplete_nine_direction_two_rng_support"
        elif not (np.isfinite(xy[i]).all() and (xy[i]>=0).all() and (xy[i]<=POSE_PIXELS).all()):
            reason="missing_train_only_native_position"
        else:
            reason=None
            phases.append(entry["phase"])
            kept.append(i)
            weights.append(native["calibration_weight"])
            strength.append(strong)
        if reason is not None:
            removed[reason]+=1
        quality_rows.append(dict(credit_id=int(credit[i]),anchor_tick=int(tick[i]),phase=entry["phase"],
                                 original_receipt_sha256=entry["original_receipt_sha256"],included_in_fit=reason is None,
                                 exclusion=reason,**native))
    choose=np.asarray(kept,dtype=np.int64)
    return dict(rgb=torch.from_numpy(arrays["rgb"][choose]),xy=torch.from_numpy(xy[choose]),
                parent=torch.from_numpy(arrays["root_move_logits"][choose]),
                outcomes=life[choose,1:].astype(np.float32),baseline_ticks=life[choose,0],baseline_valid=valid[choose,0],
                credit=credit[choose],tick=tick[choose],phase=np.asarray(phases),row=choose,
                all_credit_ids=set(credit.tolist()),quality_rows=quality_rows,
                strong=np.asarray(strength,dtype=bool).reshape(-1,DIRECTIONS),direction_weight=np.asarray(weights,dtype=np.float32),
                admission=dict(sha256=witness_sha256,physical_anchor_rows=len(anchors),full_supported_anchors=len(choose),
                               excluded=dict(removed),known_contact_cells=int(np.sum(contact[choose,1:]>=0)),
                               all_nine_tie_rows=sum(x["direction_mean_all_nine_tied"] for x in quality_rows),
                               rows_with_contact_censor_rng_conflict=sum(bool(x["rng_contact_censor_conflict_directions"]) for x in quality_rows),
                               rows_with_early_unavoidable_rng=sum(any(x["early_unavoidable_by_rng"]) for x in quality_rows),
                               all_directions_strong_rows=sum(x["included_in_fit"] and x["whole_anchor_strong"] for x in quality_rows),
                               credits=len(set(credit[choose])),mixed_survival_anchors=int(np.sum(np.ptp(life[choose,1:].mean(2),axis=1)>0))))


def phase_direction_prior(block,train,target):
    """Compute the leave-credit-out phase × direction table and global fallback."""
    mean_ticks=block["outcomes"].mean(axis=2)/SURVIVAL_HORIZON
    centered=mean_ticks-mean_ticks.mean(axis=1,keepdims=True)
    origins=block["credit"]
    phases=block["phase"]
    weights=block["direction_weight"]

    def average(group):
        units=[group[origins[group]==k] for k in np.unique(origins[group])]
        totals=np.stack([(centered[unit]*weights[unit,None]).mean(0) for unit in units]).sum(0)
        mass=sum(float(weights[unit].mean()) for unit in units)
        return totals/mass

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


def handoff_pose_initializer(path,expected_sha256,route_credit_ids):
    require((path is None)==(expected_sha256 is None),"Pose initializer and frozen SHA must be supplied together")
    if path is None:
        return None,None
    require(HEX.fullmatch(expected_sha256) and sha(path)==expected_sha256,"Frozen auxiliary pose checkpoint changed")
    pack=torch.load(path,map_location="cpu",weights_only=True)
    train=pack["training_credit_ids"]
    validation=pack["validation_credit_ids"]
    for group in (train,validation):
        require(isinstance(group,(list,tuple)) and len(group)>0 and all(type(credit) is int and credit>0 for credit in group)
                and len(set(group))==len(group),"Pose checkpoint requires exact independent source credit IDs")
    require(set(train).isdisjoint(validation) and (set(train)|set(validation)).isdisjoint(route_credit_ids|INITIAL_CREDITS),
            "Pose pretraining/validation overlaps the prospective direction original cohort")
    prototype=RelativeMoveAdvantage()
    for name in ("visual","pose"):
        expected=getattr(prototype,name).state_dict()
        supplied=pack[name]
        require(supplied.keys()==expected.keys() and all(v.dtype==expected[k].dtype and v.shape==expected[k].shape and torch.isfinite(v).all()
                                                         for k,v in supplied.items()),f"Malformed frozen pose initializer for {name}")
    return {name:pack[name] for name in ("visual","pose")},dict(sha256=expected_sha256,modules=["visual","pose"],
                training_credit_ids=list(train),validation_credit_ids=list(validation),excluded_prospective_credits=sorted(INITIAL_CREDITS))


def fit(block,train,device,initial_pose=None):
    ids=block["credit"]
    support=[train[ids[train]==k] for k in np.unique(ids[train])]
    fold_seed=SEED+sum(int(ids[group[0]]) for group in support)
    torch.manual_seed(fold_seed)
    rng=np.random.default_rng(fold_seed)
    model=RelativeMoveAdvantage().to(device)
    if initial_pose is not None:
        for name,state in initial_pose.items():
            getattr(model,name).load_state_dict(state,strict=True)
    rgb,xy=block["rgb"].to(device),block["xy"].to(device)
    mean=torch.from_numpy(block["outcomes"].mean(axis=2)/SURVIVAL_HORIZON).to(device)
    weights=torch.from_numpy(block["direction_weight"]).to(device)
    solver=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history=[]
    for step in range(1,STEPS+1):
        indices=np.array([rng.choice(support[k]) for k in rng.integers(len(support),size=BATCH)])
        loss,terms=supervised_loss(model,rgb[indices],xy[indices],mean[indices],weights[indices])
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


def concordance(estimated,actual,strong=None):
    i,j=np.triu_indices(DIRECTIONS,1)
    a=actual[:,i]-actual[:,j]
    p=estimated[:,i]-estimated[:,j]
    usable=a!=0
    if strong is not None:
        usable&=strong[:,i]&strong[:,j]
    right=((a*p>0)+.5*(p==0))[usable]
    return dict(non_tied_pairs=int(usable.sum()),value=float(right.mean()) if len(right) else None)


def evaluation(block,test,model,device):
    with torch.inference_mode():
        values,coords,_=model(block["rgb"][test].to(device))
    estimate=values.cpu().numpy()
    pose_radius=np.linalg.norm(coords.cpu().numpy()-block["xy"][test].numpy(),axis=1)
    return estimate,dict(radial_rmse_px=float(np.sqrt(np.mean(pose_radius**2))),median_px=float(np.median(pose_radius)))


def describe(estimate,root,outcomes,strong,free,free_valid):
    by_horizon={}
    rank={}
    for horizon in (64,SURVIVAL_HORIZON):
        clipped=np.minimum(outcomes,horizon)
        summary=supported_diagnostic(root,estimate,clipped)
        free_limit=np.minimum(free,horizon)
        by_horizon[str(horizon)]=dict(parent_same_intervention_value=float(summary["parent_value"].mean()),
               candidate_value=float(summary["proposed_value"].mean()),gain_ticks=float(summary["gain"].mean()),
               gain_per_common_rng=summary["gain"].mean(0).tolist(),mean_kl_nats=float(summary["kl"].mean()),
               max_kl_nats=float(summary["kl"].max()),free_matched_rng_cells=int(free_valid.sum()),
               learned_minus_measured_free_ticks=float((summary["proposed_value"][free_valid]-free_limit[free_valid]).mean()) if free_valid.any() else None,
               parent_same_intervention_minus_measured_free_ticks=float((summary["parent_value"][free_valid]-free_limit[free_valid]).mean()) if free_valid.any() else None)
        rank[str(horizon)]=per_anchor_rank(estimate,clipped,strong)
    return dict(**by_horizon[str(SURVIVAL_HORIZON)], supported_by_horizon=by_horizon,
                per_anchor_rank_by_horizon=rank,direction_concordance=concordance(estimate,outcomes.mean(2)),
                strong_direction_concordance=concordance(estimate,outcomes.mean(2),strong))


def fit_and_score(config,train,test,device,initial_pose,pose_x):
    visual,curves=fit(config,train,device,initial_pose)
    relative,pose_metrics=evaluation(config,test,visual,device)
    prior,prior_evidence=phase_direction_prior(config,train,test)
    controls,clock_evidence=clock_priors(config,train,test,pose_x)
    scores=dict(visual_relative=relative,phase_prior=prior,**controls)
    root=config["parent"][test].numpy()
    outcomes=config["outcomes"][test]
    strong=config["strong"][test]
    free=config["baseline_ticks"][test]
    free_valid=config["baseline_valid"][test]
    answers={k:describe(v,root,outcomes,strong,free,free_valid) for k,v in scores.items()}
    evidence=dict(pose=pose_metrics,curves=curves,phase_prior_support=prior_evidence,clock_baseline_support=clock_evidence,
                  measured_potentials={str(h):potentials(outcomes,free,free_valid,h) for h in (64,SURVIVAL_HORIZON)},
                  free_parent_observed_mean=float(free[free_valid].mean()) if free_valid.any() else None,
                  free_parent_observed_arms=int(free_valid.sum()))
    state={key:value.detach().cpu() for key,value in visual.state_dict().items()}
    return scores,answers,evidence,state


def cross_clock(config,device,initial_pose,pose_x,clocks=NATIVE_CLOCKS):
    outputs={}
    for left,right in (clocks,clocks[::-1]):
        test=np.flatnonzero(config["tick"]==right)
        eligible=config["tick"]==left
        excludes=np.unique(config["credit"][test])
        train=np.flatnonzero(eligible & ~np.isin(config["credit"],excludes))
        key=f"{left}_to_{right}"
        if not len(train) or not len(test):
            outputs[key]=dict(status="insufficient independent original clock support",train_anchors=len(train),test_anchors=len(test))
            continue
        _,scores,evidence,_=fit_and_score(config,train,test,device,initial_pose,pose_x)
        outputs[key]=dict(status="scored",train_credits=np.unique(config["credit"][train]).tolist(),test_credits=excludes.tolist(),
                          test_anchor_indices=config["row"][test].tolist(),scores=scores,**evidence)
    return outputs


def acquisition_strata(config,estimates):
    """Describe existing whole-credit held predictions by acquisition regime and clock."""
    groups={}
    for i,source_row in enumerate(config["row"]):
        row=config["quality_rows"][source_row]
        if "anchor_window" in row:
            low,high=row["anchor_window"]
            labels=("adaptive",f"adaptive_{low}_{high}",f"adaptive_literal_{row['anchor_tick']}")
            if "state_evidence" in row:
                labels+=("endeavor_"+row["state_evidence"],)
        else:
            labels=("fixed",f"fixed_literal_{row['anchor_tick']}")
        for label in labels:
            groups.setdefault(label,[]).append(i)
    root=config["parent"].numpy()
    report={}
    for label,positions in sorted(groups.items()):
        idx=np.asarray(positions)
        credits=np.unique(config["credit"][idx])
        metrics={}
        for name,values in estimates.items():
            held=[]
            for credit in credits:
                scoped=idx[config["credit"][idx]==credit]
                held.append(describe(values[scoped],root[scoped],config["outcomes"][scoped],config["strong"][scoped],
                                     config["baseline_ticks"][scoped],config["baseline_valid"][scoped]))
            metrics[name]={}
            for horizon in ("64",str(SURVIVAL_HORIZON)):
                horizon_rows=[item["supported_by_horizon"][horizon] for item in held]
                vs_free=[item["learned_minus_measured_free_ticks"] for item in horizon_rows
                         if item["learned_minus_measured_free_ticks"] is not None]
                metrics[name][horizon]=dict(credit_macro_gain_ticks=float(np.mean([item["gain_ticks"] for item in horizon_rows])),
                                             credit_macro_minus_measured_free_ticks=float(np.mean(vs_free)) if vs_free else None,
                                             credits_with_free_measurement=len(vs_free))
        report[label]=dict(credits=credits.tolist(),anchors=len(idx),
                           literal_tick_counts=dict(sorted(Counter(config["tick"][idx].tolist()).items())),metrics=metrics)
    return report


def run(args):
    start=time.monotonic()
    config=read_admission(args.npz,args.admission,args.admission_sha256)
    initial_pose,initializer=handoff_pose_initializer(args.pose_initializer,args.pose_initializer_sha256,config["all_credit_ids"])
    credits=np.unique(config["credit"])
    device=torch.device(args.device)
    torch.set_num_threads(2)
    args.output.mkdir()
    quality=args.output/"native-quality.json"
    oracle={}
    for i,row in enumerate(config["row"]):
        oracle[str(row)]={str(h):potentials(config["outcomes"][i:i+1],config["baseline_ticks"][i:i+1],config["baseline_valid"][i:i+1],h)
                          for h in (64,SURVIVAL_HORIZON)}
    write(quality,dict(admission=config["admission"],npz_sha256=sha(args.npz),code_sha256=sha(Path(__file__)),
                       early_contact_ticks=EARLY_CONTACT_TICKS,tie_calibration_weight=TIED_CALIBRATION_WEIGHT,
                       pose_initializer=initializer,all_physical_arrays_preserved=True,rows=config["quality_rows"],
                       unanchored_physical_sources=config["unanchored_physical_sources"],
                       excluded_physical_sources=config["excluded_physical_sources"],
                       best_fixed_forced_direction_and_measured_free=oracle))
    if args.quality_only:
        print(json.dumps(config["admission"]),flush=True)
        return
    require(len(credits)>=2 and config["admission"]["mixed_survival_anchors"]>0,"Independent test credits and physically heterogeneous actual direction outcomes are required")
    folds=[]
    prediction={}
    held_estimates={}
    fold_states={}
    pose_x=frozen_horizontal_pose(config,initial_pose,device)
    for credit in credits:
        train=np.flatnonzero(config["credit"]!=credit)
        test=np.flatnonzero(config["credit"]==credit)
        estimates,metrics,evidence,state=fit_and_score(config,train,test,device,initial_pose,pose_x)
        fold_states[int(credit)]=state
        fold=dict(held_credit=int(credit),train_credits=[int(n) for n in np.unique(config["credit"][train])],
                  anchor_count=len(test),anchor_indices=config["row"][test].tolist(),**metrics,**evidence)
        prediction[f"{credit}_source_index"]=config["row"][test]
        for key,values in estimates.items():
            archive_name="estimate" if key=="visual_relative" else key
            prediction[f"{credit}_{archive_name}"]=values
            if key not in held_estimates:
                held_estimates[key]=np.empty((len(config["row"]),DIRECTIONS),dtype=np.float32)
            held_estimates[key][test]=values
        folds.append(fold)
        print(json.dumps(fold),flush=True)
    a=np.asarray([r["visual_relative"]["gain_ticks"] for r in folds])
    b=np.asarray([r["phase_prior"]["gain_ticks"] for r in folds])
    bootstrap=np.random.default_rng(SEED).integers(0,len(a),size=(12000,len(a)))
    bounds=lambda scores:np.quantile(scores[bootstrap].mean(1),[.025,.975]).tolist()
    strong_folds=[r for r in folds if r["visual_relative"]["strong_direction_concordance"]["non_tied_pairs"]>0]
    strong_improvement=[r["visual_relative"]["strong_direction_concordance"]["value"]-r["phase_prior"]["strong_direction_concordance"]["value"]
                        for r in strong_folds]
    rank_gain=float(np.mean(strong_improvement)) if strong_improvement else None
    storage=args.output/"out-of-credit-estimates.npz"
    np.savez_compressed(storage,**prediction)
    fold_weights=args.output/"out-of-credit-checkpoints.pt"
    torch.save(fold_states,fold_weights)
    sensitivity=config["admission"].get("endeavor_outcome_mode")=="outcome-only-sensitivity"
    report=dict(status="whole-credit development diagnostic only",admission=config["admission"],
                 source_npz_sha256=sha(args.npz),code_sha256=sha(Path(__file__)),folds=folds,device=str(device),
                 original_native_quality_sha256=sha(quality),pose_initializer=initializer,
                 action_identity="native Move 0–8, elementwise standardized advantage, baseline excluded from both mixtures",
                 estimand="Empirical H160 restricted survival for observed 16-tick Move treatments and the same no-Bomb a6e1 continuation, averaged across two common physical branches",
                 phase_usage="Only the held-fold nonvisual phase × direction comparator sees phase. Native XY supervises pose during fit and is absent from inference.",
                 native_horizon=SURVIVAL_HORIZON,forced_initial_ticks=FORCED_TICKS,logit_mix_scale=MIXTURE_SCALE,standardization_floor=ADVANTAGE_SCALE_FLOOR,
                 credit_macro=dict(visual_gain_ticks=float(a.mean()),phase_prior_gain_ticks=float(b.mean()),
                       visual_gain_credit_bootstrap_95=bounds(a),phase_prior_gain_credit_bootstrap_95=bounds(b),
                       paired_visual_minus_prior_ticks=float((a-b).mean()),paired_credit_bootstrap_95=bounds(a-b)),
                 strong_ranking=dict(contributing_credits=len(strong_folds),contributing_non_tied_pairs=sum(r["visual_relative"]["strong_direction_concordance"]["non_tied_pairs"] for r in strong_folds),
                                     visual_minus_phase_prior_rank=rank_gain,weak_physical_values_retained=True),
                 initial_eight_credit_point_gate=bool(not sensitivity and len(credits)>=8 and a.mean()>0 and rank_gain is not None and rank_gain>0),
                 exploratory_small_cohort=bool(len(credits)<8),
                 cross_clock_2200_3200=cross_clock(config,device,initial_pose,pose_x),
                 cross_clock_2200_2912=cross_clock(config,device,initial_pose,pose_x,(2200,2912)),
                 conditional_permutation_null=permutation_checks(config["parent"].numpy(),held_estimates,config["outcomes"],config["strong"],config["credit"]),
                 clock_pose_prior_available=initial_pose is not None,
                 folds_archive_sha256=sha(storage),out_of_credit_checkpoints_sha256=sha(fold_weights),
                 runtime_seconds=time.monotonic()-start,policy_deployments=0)
    if "source_timing_counts" in config["admission"]:
        report["held_acquisition_strata"]=acquisition_strata(config,held_estimates)
    write(args.output/"report.json",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("npz","admission","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--admission-sha256",required=True)
    cli.add_argument("--pose-initializer",type=Path)
    cli.add_argument("--pose-initializer-sha256")
    cli.add_argument("--quality-only",action="store_true")
    cli.add_argument("--device",default="cpu")
    run(cli.parse_args())
