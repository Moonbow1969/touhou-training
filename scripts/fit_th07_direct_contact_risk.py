"""Fit observed TH07 contact risk with source-grouped original TRAIN validation."""

import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.fit_th07_focus_only import write
from scripts.fit_th07_stage1_movement_head import encode
from scripts.score_th07_ordinary_contact_training import qualified_ticks
from scripts.score_th07_ordinary_shadow import records
from scripts.th07_retail_fragment_intake import PARENT, require, sha


REGULARIZATION=.04


def collect(study, receipt_digest, model):
    summary=study/"direct-contact-summary.json"
    require(sha(summary)==receipt_digest,"The signed direct contact intake changed")
    report=json.loads(summary.read_bytes())
    require(report["role"]=="train" and report["parent_sha256"]==PARENT
            and sha(study/"protocol.json")==report["protocol_sha256"],"Wrong native TRAIN study")
    for result in report["originals"]:
        if not result["contact_input_qualified"]:
            continue
        seed=result["seed"]
        source=study/"raw"/f"{seed}-parent"
        transfer=source/"source-transfer.json"
        require(sha(transfer)==result["source_transfer_sha256"],"Original policy camera source changed")
        manifest=json.loads(transfer.read_bytes())["member_sha256"]
        for name in ("record-stage1.bin","policy-trace.npz"):
            require(sha(source/name)==manifest[name],"A signed original record changed")
        raw=source/"contact-observer/original-contact.csv"
        require(sha(raw)==result["sidecar"][raw.name],"Original direct camera-to-contact proof changed")
        replay=(source/"record-stage1.bin").read_bytes()
        slots=list(struct.iter_unpack("<HH",replay[44:]))
        states,_,_=qualified_ticks(raw,slots)
        labels=study/f"contact-camera-labels-{seed}.csv"
        require(sha(labels)==result["label_sha256"],"Original future contact labels changed")
        rows=[r for r in records(labels) if r["contact_within_32"]!="" and r["contact_within_64"]!=""]
        idx=np.array([int(r["original_decision"]) for r in rows])
        ticks=np.array([int(r["native_tick"]) for r in rows])
        y=np.array([[int(r["contact_within_32"]),int(r["contact_within_64"])] for r in rows])
        require(len(rows) and np.all(y[:,0]<=y[:,1]) and np.all(idx>0),"Wrong native contact horizon ordering")
        with np.load(source/"policy-trace.npz",allow_pickle=False) as camera:
            require(np.array_equal(ticks,camera["native_tick"][idx])
                    and np.array_equal(ticks-4,camera["native_tick"][idx-1]),
                    "Risk input is missing an actual four-tick predecessor")
            pix=camera["frames"]
            current=pix[idx]
            delta=np.abs(current.astype(np.int16)-pix[idx-1]).astype(np.uint8)
        neural,parity=encode(model,np.stack((current,delta),axis=1),"cpu")
        clock_stock=np.column_stack((ticks,np.log1p(ticks),[states[t]["lives"] for t in ticks],
                                    [states[t]["bombs"] for t in ticks]))
        yield dict(seed=seed,host=result["host"],features=neural.double(),
                   context=torch.from_numpy(clock_stock).double(),y=torch.from_numpy(y).double(),
                   native_contacts=len(result["direct_contact_events"]),parity=parity,label_sha256=result["label_sha256"])


def input_types(sample):
    x,c=sample["features"],sample["context"]
    return dict(intercept=x[:,:0],clock_stock=c,camera=x,clock_stock_camera=torch.cat((c,x),dim=1))


def fit(groups, arm):
    data=torch.cat([input_types(r)[arm] for r in groups])
    labels=torch.cat([r["y"] for r in groups])
    weights=torch.cat([torch.full((len(r["y"]),),1/len(r["y"]),dtype=torch.float64) for r in groups])
    weights/=weights.sum()
    center=(data*weights[:,None]).sum(0)
    scale=((data-center).square()*weights[:,None]).sum(0).sqrt().clamp_min(.05)
    features=(data-center)/scale
    matrix=torch.zeros((features.shape[1],2),dtype=torch.float64,requires_grad=True)
    bias=torch.zeros(2,dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([matrix,bias],max_iter=80,line_search_fn="strong_wolfe",
                                tolerance_grad=1e-9,tolerance_change=1e-12)
    diagnostic=[]

    def loss():
        optimizer.zero_grad()
        logits=features@matrix+bias
        losses=F.binary_cross_entropy_with_logits(logits,labels,reduction="none")
        joint=losses[:,0]+losses[:,1]*(1-labels[:,0])
        total=(weights*joint).sum()+REGULARIZATION*matrix.square().sum()/2
        total.backward()
        diagnostic.append(float(total.detach()))
        return total

    optimizer.step(loss)
    require(np.isfinite(diagnostic).all() and diagnostic[-1]<=diagnostic[0]+1e-9,"Contact risk fit did not converge")
    return dict(matrix=matrix.detach(),bias=bias.detach(),center=center,scale=scale),dict(
        initial=diagnostic[0],final=diagnostic[-1],closures=len(diagnostic))


def evaluate(model, arm, sample):
    x=(input_types(sample)[arm]-model["center"])/model["scale"]
    raw=(x@model["matrix"]+model["bias"]).sigmoid()
    p=torch.column_stack((raw[:,0],raw[:,0]+(1-raw[:,0])*raw[:,1]))
    target=sample["y"]
    score={}
    for i,horizon in enumerate((32,64)):
        valid=p[:,i]
        y=target[:,i]
        positive,negative=valid[y>0],valid[y==0]
        if len(positive) and len(negative):
            pair=positive[:,None]-negative[None,:]
            rank=float(((pair>0).double()+.5*(pair==0)).mean())
        else:
            rank=None
        score[str(horizon)]=dict(nll=float(F.binary_cross_entropy(valid.clamp(1e-10,1-1e-10),y)),
                                 brier=float((valid-y).square().mean()),auc=rank,
                                 observed_rate=float(y.mean()),estimated_rate=float(valid.mean()))
    return score


def run(parent,out,banks):
    require(sha(parent)==PARENT,"The frozen original actor changed")
    torch.set_num_threads(2)
    started=time.monotonic()
    out.mkdir()
    actor=torch.jit.load(str(parent),map_location="cpu").eval()
    data=[case for study,digest in banks for case in collect(Path(study),digest,actor)]
    require(len(data)>=2 and len({d["seed"] for d in data})==len(data),"Need independently initialized original sources")
    arms=tuple(input_types(data[0]))
    protocol=dict(role="train",source_summary_sha256=[pair[1] for pair in banks],actor_sha256=PARENT,
                  code_sha256=sha(Path(__file__)),ridge=REGULARIZATION,independent_sources=len(data),
                  unique_camera_decisions=sum(len(row["y"]) for row in data),
                  outcome="Direct physically observed controllable state 0 to hit state 2 with original replay collision bit.",
                  loss="Two conditional 32-tick likelihood terms. Camera and clock/stock controls use identical actual labels and credits.",
                  original_runtime="The actor consumes no risk output during the diagnostic.")
    write(out/"protocol.json",protocol)
    folds={}
    for source in data:
        other=[row for row in data if row is not source]
        row={}
        for arm in arms:
            weights,losses=fit(other,arm)
            row[arm]=dict(stats=evaluate(weights,arm,source),optimization=losses)
        folds[str(source["seed"])]=row
        print(json.dumps({source["seed"]:{arm:row[arm]["stats"] for arm in arms}}),flush=True)
    macro={arm:{str(h):{key:float(np.mean([r[arm]["stats"][str(h)][key] for r in folds.values()]))
                         for key in ("nll","brier")} for h in (32,64)} for arm in arms}
    final_weights={arm:fit(data,arm)[0] for arm in arms}
    artifact=out/"contact-risk-fit.pt"
    torch.save(final_weights,artifact)
    report=dict(protocol=protocol,folds=folds,macro=macro,fit_sha256=sha(artifact),
                actual_sources=[dict(seed=s["seed"],host=s["host"],native_contacts=s["native_contacts"],
                                     decisions=len(s["y"]),contacts_horizon_counts=s["y"].sum(0).tolist(),
                                     label_sha256=s["label_sha256"]) for s in data],
                elapsed_seconds=time.monotonic()-started)
    write(out/"fit.json",report)
    print(json.dumps(macro),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--bank",nargs=2,action="append",required=True,metavar=("STUDY","SUMMARY_SHA256"))
    args=cli.parse_args()
    run(args.parent,args.out,args.bank)
