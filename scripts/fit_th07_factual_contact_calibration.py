"""Run the frozen factual RGB contact calibration across whole original credits."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_focus_only import write
from scripts.th07_factual_contact_dataset import HORIZONS, PROTOCOL_SHA, prepare
from scripts.th07_retail_fragment_intake import require, sha


METHODS=("B1","B2","B3","B3_native","M2","M4")
SEED=21776001
BOOTSTRAP_SEED=21776002
UPDATES=180
CLOCK_BINS=200


def design(row,method):
    ticks=row["ticks"]
    if method=="B1":
        return np.ones((len(ticks),1),dtype=np.float32)
    bins=ticks//60
    require((bins<CLOCK_BINS).all(),"Original clock is outside the fixed baseline lattice")
    time_columns=np.concatenate((np.eye(CLOCK_BINS,dtype=np.float32)[bins],(ticks/12000).astype(np.float32)[:,None]),axis=1)
    pose=(row["native_pose"] if method=="B3_native" else row["pixel_pose"])*2-1
    if method=="B2":
        return time_columns
    if method in ("B3","B3_native"):
        return np.concatenate((time_columns,pose,np.square(pose)),axis=1)
    visual=row["appearance"] if method=="M4" else np.repeat(row["appearance"][:,2:3],3,axis=1)
    return np.concatenate((pose,np.square(pose),visual.reshape(len(ticks),-1)),axis=1)


def fit_head(data,held,method,device):
    blocks=[design(row,method) for row in data]
    anchors=design(held,method)
    if method=="B1":
        rates=[np.asarray([np.mean(y[y[:,i]>=0,i]) for i in range(2)]) for y in (row["labels"] for row in data)]
        return np.broadcast_to(np.stack(rates).mean(0),(len(anchors),2)).copy(),[],None
    x=np.concatenate(blocks)
    if method in ("M2","M4"):
        # Only the fold's training origins determine normalization.
        reference=x[:,4:].mean(0)
        scale=np.maximum(x[:,4:].std(0),.03)
        x[:,4:]=(x[:,4:]-reference)/scale
        anchors[:,4:]=(anchors[:,4:]-reference)/scale
        feature_scaler=dict(mean=reference,scale=scale)
    else:
        feature_scaler=None
    training=np.concatenate([row["labels"] for row in data])
    masks=[row["labels"]>=0 for row in data]
    weights=np.concatenate([mask/np.maximum(1,mask.sum(0)) for mask in masks]).astype(np.float32)/len(data)
    observed=torch.as_tensor(training.clip(0,1),device=device,dtype=torch.float32)
    mass=torch.from_numpy(weights).to(device)
    train=torch.from_numpy(x).to(device)
    test=torch.from_numpy(anchors).to(device)
    torch.manual_seed(SEED+held["seed"])
    model=nn.Sequential(nn.Linear(train.shape[-1],32),nn.SiLU(),nn.Linear(32,2)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    trace=[]
    for step in range(1,UPDATES+1):
        logits=model(train)
        loss=(F.binary_cross_entropy_with_logits(logits,observed,reduction="none")*mass).sum()/2
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (1,60,120,180):
            entry=float(loss.detach())
            require(np.isfinite(entry),"Nonfinite registered contact loss")
            trace.append(dict(update=step,credit_macro_bce=entry))
    with torch.inference_mode():
        predict=model(test).sigmoid().cpu().numpy()
    model_state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    scale_state=None if feature_scaler is None else {k:torch.from_numpy(v) for k,v in feature_scaler.items()}
    return predict,trace,dict(linear_head=model_state,feature_scaler=scale_state)


def average_precision(y,probability):
    positives=int(y.sum())
    if not positives:
        return None
    order=np.argsort(-probability,kind="stable")
    labels=y[order]
    p=probability[order]
    cut=np.r_[np.flatnonzero(p[1:]!=p[:-1]),len(p)-1]
    true=np.cumsum(labels)[cut]
    return float(np.sum(np.diff(np.r_[0,true])*true/(cut+1))/positives)


def metrics(y,probability):
    if not len(y):
        return None
    error=probability-y
    safe=np.clip(probability.astype(float),1e-7,1-1e-7)
    cells=np.minimum((probability*10).astype(int),9)
    bins=[]
    for i in range(10):
        active=cells==i
        n=int(active.sum())
        bins.append(dict(bin=i,rows=n,mean_probability=float(probability[active].mean()) if n else None,
                         actual_rate=float(y[active].mean()) if n else None))
    return dict(rows=len(y),positive_rows=int(y.sum()),prevalence=float(y.mean()),auprc=average_precision(y,probability),
                mean_probability=float(probability.mean()),brier=float(np.mean(error**2)),
                nll=float(np.mean(-y*np.log(safe)-(1-y)*np.log(1-safe))),
                ece_10=float(sum(b["rows"]*abs(b["mean_probability"]-b["actual_rate"]) for b in bins if b["rows"])/len(y)),
                calibration_bins=bins)


def alert(rows,predictions,method,horizon):
    field=HORIZONS.index(horizon)
    negative=np.sort(np.concatenate([predictions[row["seed"]][method][row["labels"][:,field]==0,field] for row in rows]))
    budget=int(.02*len(negative))
    threshold=float(np.nextafter(np.float64(negative[len(negative)-budget-1]),np.inf))
    reports=[]
    for row in rows:
        native=row["labels"][:,field]
        prob=predictions[row["seed"]][method][:,field].astype(np.float64)
        hit=row["event"]
        events=[]
        for id in np.unique(hit[native==1]):
            relevant=(hit==id)&(native==1)&(prob>=threshold)
            events.append(dict(original_contact_tick=int(id),first_alert_lead_ticks=int(id-row["ticks"][relevant].min()) if relevant.any() else None))
        false=int(np.count_nonzero((native==0)&(prob>=threshold)))
        neg=int(np.count_nonzero(native==0))
        reports.append(dict(seed=row["seed"],negative_decisions=neg,false_alert_decisions=false,events=events))
    events=[event["first_alert_lead_ticks"] for r in reports for event in r["events"]]
    leads=[lead for lead in events if lead is not None]
    false=sum(row["false_alert_decisions"] for row in reports)
    return dict(retrospective_threshold=threshold,negative_count=len(negative),false_alerts=false,actual_false_positive_rate=false/len(negative),
                contact_groups=len(events),alerted_contact_groups=len(leads),event_recall=len(leads)/len(events),
                earliest_alert_lead_native_ticks=leads,median_alert_lead_ticks=float(np.median(leads)) if leads else None,by_original=reports)


def relative_bootstrap(a,b):
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    samples=rng.integers(len(a),size=(20000,len(a)))
    rel=(a[samples].mean(1)-b[samples].mean(1))/b[samples].mean(1)
    return dict(paired_credit_count=len(a),relative_gain=float((a.mean()-b.mean())/b.mean()),
                paired_whole_credit_90pct=np.quantile(rel,[.05,.95]).tolist())


def shuffle_within_clock(rows,predictions,horizon):
    column=HORIZONS.index(horizon)
    rng=np.random.default_rng(21776003)
    score=[]
    for row in rows:
        known=row["labels"][:,column]>=0
        y=row["labels"][known,column]
        if not y.sum():
            continue
        p=predictions[row["seed"]]["M4"][known,column]
        clock=row["ticks"][known]//60
        replacements=np.tile(p,(1000,1))
        for step in np.unique(clock):
            sample=np.flatnonzero(clock==step)
            n=len(sample)
            offset=rng.integers(n,size=1000)
            positions=(np.arange(n)[None,:]+offset[:,None])%n
            replacements[:,sample]=p[sample[positions]]
        score.append(np.asarray([average_precision(y,adjusted) for adjusted in replacements]))
    return np.stack(score).mean(0)


def combine(rows,folds,predictions):
    results={}
    for horizon in HORIZONS:
        key=str(horizon)
        supports=[fold for fold in folds if fold["methods"]["M4"][key]["auprc"] is not None]
        primary=np.asarray([fold["methods"]["M4"][key]["auprc"] for fold in supports])
        control=np.asarray([fold["methods"]["B3"][key]["auprc"] for fold in supports])
        shuffled=shuffle_within_clock(rows,predictions,horizon)
        tables={}
        for method in METHODS:
            normal=[r["methods"][method][key] for r in supports]
            tables[method]={k:float(np.mean([r[k] for r in normal])) for k in ("auprc","brier","nll","ece_10","prevalence")}
        results[key]=dict(credit_macro=tables,primary_vs_B3=relative_bootstrap(primary,control),
                clock_shuffle=dict(draws=len(shuffled),observed_macro_auprc=float(primary.mean()),mean_macro_auprc=float(shuffled.mean()),
                    percentile_95=float(np.quantile(shuffled,.95)),upper_tail_probability=float((1+(shuffled>=primary.mean()).sum())/(1+len(shuffled)))),
                retrospective_alerts={method:alert(rows,predictions,method,horizon) for method in METHODS})
    h32=results["32"]
    primary=h32["primary_vs_B3"]
    detection=h32["retrospective_alerts"]["M4"]
    pass_parts=dict(relative_auprc_gain_at_least_25_percent=primary["relative_gain"]>=.25,
                    whole_credit_90pct_relative_lower_above_zero=primary["paired_whole_credit_90pct"][0]>0,
                    physical_event_recall_at_least_50_percent=detection["event_recall"]>=.5,
                    held_negative_fpr_at_most_2_percent=detection["actual_false_positive_rate"]<=.02)
    return results,pass_parts


def run(args):
    require(sha(args.protocol)==PROTOCOL_SHA,"Prospective calibration protocol changed")
    plan=json.loads(args.protocol.read_bytes())
    require(args.device=="cuda:0" and torch.cuda.is_available(),"The recorded training device must be CUDA")
    device=torch.device(args.device)
    require("4070" in torch.cuda.get_device_name(device),"Expected the authorized RTX 4070")
    torch.set_num_threads(2)
    start=time.monotonic()
    args.output.mkdir()
    rows=prepare(args.data,plan,device,args.output)
    passed=time.monotonic()
    # Photons define model inputs. No tensor with native position appears in M2/M4 predictions.
    write(args.output/"source-audit.json",dict(protocol_sha256=PROTOCOL_SHA,originals=[r["proof"] for r in rows],
                                              uses_repository_held_sources=0,localizer_training_originals=plan["representation"]["training_originals"]))
    folds,predictions,models,arrays=[],{},{},{}
    for held in rows:
        fit_rows=[row for row in rows if row["seed"]!=held["seed"]]
        score,states,method_data={},{},{}
        arrays[f"{held['seed']}_ticks"]=held["ticks"]
        arrays[f"{held['seed']}_labels"]=held["labels"]
        arrays[f"{held['seed']}_original_contact_tick"]=held["event"]
        for method in METHODS:
            p,history,state=fit_head(fit_rows,held,method,device)
            method_data[method]=p
            states[method]=state
            arrays[f"{held['seed']}_{method}"]=p
            rule=dict(history=history,non_monotonic_predictions=int(np.count_nonzero(p[:,0]>p[:,1])))
            for i,horizon in enumerate(HORIZONS):
                y=held["labels"][:,i]
                known=y>=0
                row=metrics(y[known],p[known,i])
                late=known&(held["ticks"]>=5800)
                rule[str(horizon)]=row
                rule["late_"+str(horizon)]=metrics(y[late],p[late,i])
            score[method]=rule
        fold=dict(held_original=held["seed"],training_originals=[r["seed"] for r in fit_rows],methods=score)
        folds.append(fold)
        predictions[held["seed"]]=method_data
        models[held["seed"]]=states
        print(json.dumps(fold),flush=True)
    np.savez_compressed(args.output/"out-of-original-predictions.npz",**arrays)
    torch.save(models,args.output/"calibration-heads.pt")
    aggregate,gates=combine(rows,folds,predictions)
    bind={name:sha(args.output/name) for name in ("source-audit.json","out-of-original-predictions.npz","calibration-heads.pt")}
    write(args.output/"report.json",dict(protocol_sha256=PROTOCOL_SHA,source_code_sha256=sha(Path(__file__)),
          dataset_code_sha256=sha(Path(__file__).with_name("th07_factual_contact_dataset.py")),device=torch.cuda.get_device_name(device),
          total_runtime_seconds=time.monotonic()-start,preparation_seconds=passed-start,originals=len(rows),folds=folds,
          aggregate=aggregate,registered_gates=gates,passes_registered_gate=all(gates.values()),artifacts_sha256=bind,
          optimizer_updates=8*5*180,repository_held_sources=0,policy_deployments=0,causal_inference=False))
    print(json.dumps(dict(primary=aggregate["32"]["primary_vs_B3"],alerts=aggregate["32"]["retrospective_alerts"]["M4"],gates=gates)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("data","protocol","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())
