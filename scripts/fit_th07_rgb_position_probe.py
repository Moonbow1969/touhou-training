"""Three-original paired test of low gray, native gray and native RGB for sprite localization."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_contact_rgb_ladder import (
    EXPECTED, WINDOW_RADIUS, archive_bytes, camera_frames, gray, load, playback_rows, quarter, unique_alignment,
)
from scripts.fit_th07_focus_only import write
from scripts.fit_th07_navigation_auxiliary import ORIGINAL_WH, errors
from scripts.score_th07_ordinary_contact_training import qualified_ticks
from scripts.th07_retail_fragment_intake import PARENT, require, sha


RGB_REPORT = "0f30172367eeddbd83f06159b4f48d2cf5450f74922b1ab6be3839b5b1f606bb"
MODES = ("low_gray","native_gray","native_rgb")
UPDATES = 240
PER_ORIGINAL = 12
SEED = 21771024


def unpack(study, proof, native_dir):
    reg=load(study/"registration.json")
    custody=load(study/"source-custody.json")
    seed=reg["seed"]
    require(seed==proof["source_seed"] and reg["source_role"]=="train" and reg["role"]=="engineering" and reg["source_actor"]==PARENT,
            "High-resolution sample is outside the prior verified TRAIN group")
    for name,key in (("registration.json","enrollment_sha256"),("source-custody.json","source_custody_sha256"),
                     ("source.tar.gz","source_archive_sha256"),("verified.json","verifier_sha256"),("frame-index.json","sealed_frame_index_sha256")):
        require(sha(study/name)==proof[key],"An independent native RGB artifact changed")
    source=native_dir/"raw"/f"{seed}-parent"
    original=load(source/"verified.json")
    require(original["role"]=="train" and original["seed"]==seed and original["sha256"]==PARENT and original["passed"],
            "Ordinary native TRAIN custody changed")
    case=source/"contact-observer"/"original-contact.csv"
    for path,key in ((source/"record-stage1.bin","stage1_record_sha256"),(source/"official-policy.rpy","replay_sha256"),
                     (case,"original_contact_sha256"),(source/"verified.json","native_original_receipt_sha256")):
        require(sha(path)==reg[key],"Original contact or replay input differs")
    features=archive_bytes(study/"source.tar.gz",custody["members"])
    slots=list(struct.iter_unpack("<HH",(source/"record-stage1.bin").read_bytes()[44:]))
    clock,c,_=qualified_ticks(case,slots)
    replay=playback_rows(features["replay/native-state.csv"],slots)
    columns,keys,proof_lag=unique_alignment(replay,clock)
    require(proof_lag==proof["exact_calibration"],"The verified lookup clock changed")
    frames=camera_frames(features,load(study/"frame-index.json"),replay,clock,columns,keys)
    ticks=sorted({t for w in load(study/"verified.json")["windows"]
                    for t in range(w["center"]-WINDOW_RADIUS,w["center"]+WINDOW_RADIUS+1)})
    accepted=[]
    unavailable=Counter()
    for tick in ticks:
        if tick not in frames or tick-4 not in frames:
            unavailable["missing_physical_current_or_past_camera"]+=1
        elif any(s not in clock or clock[s]["state"]!=0 or clock[s]["bomb_active"]
                 or clock[s]["misses"]!=clock[tick]["misses"] for s in range(tick-4,tick+1)):
            unavailable["outside_known_controllable_original_state0"]+=1
        else:
            accepted.append(tick)
    data={key:[] for key in MODES}
    positions=[]
    image_choices={}
    for t in sorted({s for t in accepted for s in (t,t-4)}):
        picture=frames[t]
        gray_picture=gray(picture)
        image_choices[t]=dict(native_rgb=picture.transpose(2,0,1),native_gray=gray_picture[None],
                              low_gray=quarter(gray_picture)[None])
    for t in accepted:
        for mode in MODES:
            now,preceding=(image_choices[s][mode] for s in (t,t-4))
            delta=np.abs(now.astype(np.int16)-preceding.astype(np.int16)).astype(np.uint8)
            data[mode].append(np.stack((now,delta)))
        positions.append([clock[t][x] for x in ("x","y")])
    xy=np.asarray(positions,dtype=np.float32)
    require(len(xy)>0 and np.all(xy>=0) and np.all(xy<=np.asarray(ORIGINAL_WH)),"No valid original aerial coordinate data")
    return dict(seed=seed,ticks=np.asarray(accepted),xy=torch.from_numpy(xy),modes={name:torch.from_numpy(np.stack(x)) for name,x in data.items()},
                custody=dict(seed=seed,source_custody_sha256=proof["source_custody_sha256"],input_archive_sha256=proof["source_archive_sha256"],
                    role="TRAIN original; engineering playback",exact_targets=len(accepted),excluded=dict(unavailable),
                    physical_native_state0_ticks=list(accepted),original_clock_conflicts=c,late_4000=int(np.sum(np.asarray(accepted)>=4000))))


class CameraPosition(nn.Module):
    """One shared parameterization and normalized output lattice across input sizes."""

    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(6,16,5,stride=2,padding=2),nn.SiLU(),
                                   nn.Conv2d(16,24,3,stride=2,padding=1),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(24,32,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(32,32,3,dilation=2,padding=2),nn.SiLU(),nn.Conv2d(32,1,1))
        yy,xx=torch.meshgrid((torch.arange(28)+.5)/28,(torch.arange(24)+.5)/24,indexing="ij")
        self.register_buffer("centers",torch.stack((xx.flatten(),yy.flatten()),1))

    def forward(self,image):
        x=image.float().div(255).expand(-1,-1,3,-1,-1).flatten(1,2)
        encoded=self.encoder(x)
        heat=self.context(F.adaptive_max_pool2d(encoded,(28,24))).flatten(1)
        return heat.softmax(1)@self.centers,heat


def fit(rows, mode, dev):
    n=SEED+sum(r["seed"] for r in rows)
    rng=np.random.default_rng(n)
    torch.manual_seed(n)
    model=CameraPosition().to(dev)
    solver=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    scaler=torch.tensor(ORIGINAL_WH,device=dev)
    data=[(r["modes"][mode].to(dev),r["xy"].to(dev)) for r in rows]
    log=[]
    for s in range(1,UPDATES+1):
        indices=[rng.integers(len(x),size=PER_ORIGINAL) for x,_ in data]
        image=torch.cat([x[k] for (x,_),k in zip(data,indices,strict=True)])
        xy=torch.cat([y[k] for (_,y),k in zip(data,indices,strict=True)])/scaler
        pose,heat=model(image)
        radius=(xy[:,None]-model.centers[None])*torch.tensor([24.,28.],device=dev)
        target=(radius.square().sum(2)*-.5).softmax(1)
        position_loss=F.smooth_l1_loss(pose,xy,beta=.05)
        heat_loss=-(target*heat.log_softmax(1)).sum(1).mean()
        loss=4*position_loss+.26*heat_loss
        solver.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        solver.step()
        if s in (1,UPDATES) or s%60==0:
            require(torch.isfinite(loss),"Position-only camera probe became nonfinite")
            log.append(dict(update=s,full_objective=float(loss.detach()),coordinate=float(position_loss.detach()),heatmap=float(heat_loss.detach())))
    return model.eval(),log


def evaluate(model,rows,mode,dev):
    with torch.inference_mode():
        return np.concatenate([model(x.to(dev))[0].cpu().numpy() for x in rows["modes"][mode].split(32)])*np.asarray(ORIGINAL_WH)


def aggregate(rows):
    result={}
    for scope in ("all","late_4000"):
        enrolled=[r["scope"][scope] for r in rows if scope in r["scope"]]
        if not enrolled:
            continue
        report=dict(originals=len(enrolled),total_rows=sum(r["rows"] for r in enrolled),metrics={})
        n=np.random.default_rng(SEED).integers(0,len(enrolled),size=(12000,len(enrolled)))
        for mode in ("training_median",*MODES):
            report["metrics"][mode]={k:dict(mean=float((a:=np.asarray([r[mode][k] for r in enrolled])).mean()),
                    credit_bootstrap_95=np.quantile(a[n].mean(1),[.025,.975]).tolist() if len(enrolled)>1 else None) for k in enrolled[0][mode]}
        gains={}
        for mode in MODES[1:]:
            a=np.asarray([r["low_gray"]["radial_rmse"]-r[mode]["radial_rmse"] for r in enrolled])
            gains[mode]=dict(macro_radial_rmse_reduction=float(a.mean()),better_originals=int((a>0).sum()),
                             paired_credit_bootstrap_95=np.quantile(a[n].mean(1),[.025,.975]).tolist() if len(enrolled)>1 else None)
        report["against_matched_low_gray"]=gains
        result[scope]=report
    return result


def run(args):
    require(sha(args.rgb/"report.json")==RGB_REPORT,"The previously fitted RGB cohort changed")
    previous=load(args.rgb/"report.json")
    require(sha(args.rgb/"source-audit.json")==previous["source_audit_sha256"],"Signed RGB provenance changed")
    registry={row["source_seed"]:row for row in load(args.rgb/"source-audit.json")["originals"]}
    require(tuple(sorted(registry))==EXPECTED,"Unexpected movement-probe origins")
    torch.set_num_threads(2)
    start=time.monotonic()
    args.output.mkdir()
    dev=torch.device(args.device)
    data=[unpack(args.capture_root/f"th07-true-color-contact-replay-{seed}-qualified",registry[seed],
                 args.pilot if seed in (21770621,21770622) else args.expansion) for seed in EXPECTED]
    protocol=dict(role="original TRAIN-only camera diagnosis",registered_independent_origins=list(EXPECTED),
                  parent_rgb_cohort_report_sha256=RGB_REPORT,code_sha256=sha(Path(__file__)),device=str(dev),
                  physical_current_history="Exact current frame and t−4 difference at each qualified actual replay capture tick. Same times, state0 native labels and loss across modes.",
                  held_group_partition="Leave one whole original out while fitting the other two. No crops use native coordinates.",
                  equal_parameters=sum(p.numel() for p in CameraPosition().parameters()),updates_per_fit=UPDATES,
                  scope_rows=sum(len(r["xy"]) for r in data),model_inputs=list(MODES),strata=["all","late_4000"],no_live_controls=True)
    write(args.output/"protocol.json",protocol)
    print(json.dumps(dict(protocol=protocol,source_audits=[r["custody"] for r in data])),flush=True)
    folds=[]
    for held in data:
        others=[r for r in data if r is not held]
        # Balance original shares for the fitted constant reference.
        center=np.stack([r["xy"].median(0).values.numpy() for r in others]).mean(0)
        pred={"training_median":np.broadcast_to(center,held["xy"].shape)}
        trace={}
        for mode in MODES:
            model,tr=fit(others,mode,dev)
            pred[mode]=evaluate(model,held,mode,dev)
            trace[mode]=tr
        actual=held["xy"].numpy()
        scope={}
        for name,select in (("all",np.ones(len(actual),dtype=bool)),("late_4000",held["ticks"]>=4000)):
            if select.any():
                scope[name]=dict(rows=int(select.sum()),**{k:errors(p[select],actual[select]) for k,p in pred.items()})
        res=dict(held_seed=held["seed"],train_seeds=[r["seed"] for r in others],scope=scope,optimizer_history=trace)
        print(json.dumps(res),flush=True)
        folds.append(res)
    artifact=args.output/"position-probe.pt"
    fitted={}
    final_history={}
    for mode in MODES:
        model,trace=fit(data,mode,dev)
        fitted[mode]={k:v.cpu() for k,v in model.state_dict().items()}
        final_history[mode]=trace
    torch.save(fitted,artifact)
    summary=aggregate(folds)
    report=dict(protocol=protocol,signed_source_audit=[r["custody"] for r in data],folds=folds,macro=summary,
                checkpoint_sha256=sha(artifact),elapsed_seconds=time.monotonic()-start,total_training_history=final_history,
                native_deployments=0)
    write(args.output/"report.json",report)
    print(json.dumps(dict(macro=summary,runtime_seconds=report["elapsed_seconds"])),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("rgb","capture-root","pilot","expansion","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--device",default="cpu")
    run(cli.parse_args())
