"""Fit camera-only TH07 localization and a four-tick action-conditioned movement auxiliary."""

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

from scripts.audit_th07_factorized_dwell import glyph
from scripts.fit_th07_focus_only import write
from scripts.fit_th07_stage1_movement_head import encode
from scripts.score_th07_ordinary_contact_training import qualified_ticks
from scripts.th07_retail_bank import direction
from scripts.th07_retail_fragment_intake import PARENT, camera_rows, require, sha, slot_words, table


SEEDS = tuple(range(21770621,21770627))+tuple(range(21770631,21770639))
G1 = "51895e1b50d0fa17329832d294cc610c9b5386a9aff39c12515cd50c60d5f665"
CORRECTED = "0267005278074b7dc3e493a2724b49d59e864ca8220662e22adc7315f8459503"
LETTY = "6e0d514cf234af25f6d6d1d3e8472fe8c63b86846370e37cc48668419c851c98"
SEED = 21771020
UPDATES = 180
PER_GROUP = 12
FOLDS = 4
ORIGINAL_WH = (384.,448.)
MOTION_UNIT = 16.


def load(path):
    return json.loads(path.read_bytes())


def sources(study, verified, original, seed, templates):
    raw = study/"raw"/f"{seed}-parent"
    transfer=raw/"source-transfer.json"
    stamp=load(transfer)
    proof=load(raw/"verified.json")
    require(verified["role"]=="train" and sha(transfer)==verified["source_transfer_sha256"]
            and proof["role"]=="train" and proof["seed"]==stamp["seed"]==seed and proof["passed"]
            and proof["sha256"]==PARENT and proof["native_rank"]==1,"Role, original identity or captured parent changed")
    for name in ("verified.json","policy-trace.npz","native-input.csv","controls.csv","applied.csv","record-stage1.bin"):
        require(sha(raw/name)==stamp["member_sha256"][name],"Signed camera or native input artifact changed")
    observer=raw/"contact-observer"/"original-contact.csv"
    require(sha(observer)==verified["contact_sensor_sha256"] and
            sha(raw/"policy-trace.npz")==verified["legacy_gray_trace_sha256"],"Current native coordinate or actual camera witness changed")
    registration=study/"protocol.json"
    plan=load(registration)
    lane,=[r for r in plan["lanes"] if r["seed"]==seed]
    require(sha(registration)==stamp["protocol_sha256"] and lane["role"]==plan["role"]=="train"
            and lane["arm"]=="parent" and lane["sha256"]==PARENT,"Current archive is outside originally enrolled TRAIN")
    if original is not None:
        require(original["seed"]==seed and original["source_transfer_sha256"]==sha(transfer),"Previously scored source is different")
    slots=list(struct.iter_unpack("<HH",(raw/"record-stage1.bin").read_bytes()[44:]))
    clock, conflicts, _=qualified_ticks(observer,slots)
    require(len(clock)==verified["exact_native_ticks"] and conflicts==verified["discarded_conflicts"],"Native observer custody does not reproduce")
    native,controls,applied=(table(raw/name) for name in ("native-input.csv","controls.csv","applied.csv"))
    live,slots_live=slot_words(raw,native,"game_start")
    require(1 in slots_live and np.all(live["shot"]==0) and np.all(live["rank"]==1) and not np.any(live["continues"]),
            "The original game differs from Normal Reimu A")
    with np.load(raw/"policy-trace.npz",allow_pickle=False) as film:
        trace={name:film[name] for name in ("frames","native_tick","camera_ns")}
    states=camera_rows(native,controls,applied,trace)
    frames,t=trace["frames"],trace["native_tick"]
    earlier=np.searchsorted(native["ns"],trace["camera_ns"],side="right")-1
    require(np.all(earlier>=0),"Original input does not have a causal clock bracket")
    stage1=(states["stage"]==1)&(native["stage"][earlier]==1)&(native["tick"][earlier]==t)
    pure_stage_grid=np.r_[False,np.diff(t)==4]&stage1&np.r_[False,stage1[:-1]]
    source_indices=np.flatnonzero(stage1)
    witness=glyph(frames[source_indices],t[source_indices],templates)
    glyph_tick=witness["tick"] if witness is not None else None
    indices,pos,past,future,acts,reasons=[],[],[],[],[],Counter()
    for i in np.flatnonzero(pure_stage_grid):
        when=int(t[i])
        physical=range(when-4,when+5)
        if any(j not in clock for j in physical):
            reasons["missing_exact_current_past_or_future_native_state"]+=1
            continue
        k=[clock[j] for j in physical]
        if not all(s["state"]==0 and s["misses"]==k[4]["misses"] and not s["bomb_active"] and
                   not(int(s["slot_event"])&6) for s in k):
            reasons["outside_stable_controllable_state0_or_active_bomb"]+=1
            continue
        after=list(range(when+1,when+5))
        if any(j not in slots_live[1] for j in after):
            reasons["unknown_native_consumed_action"]+=1
            continue
        word=int(controls["requested"][i])&247
        require(all((slots[j][0]&247)==slots_live[1][j]==(int(clock[j]["word"])&247) for j in after)
                and word==(int(applied["requested_word"][i])&247), "Independent action wave disagrees with the original record")
        if not all(slots_live[1][j]==word for j in after) or word&2:
            reasons["not_four_of_four_original_words_or_bomb_requested"]+=1
            continue
        coords=np.array([[r["x"],r["y"]] for r in (k[0],k[4],k[8])],dtype=np.float32)
        require(np.isfinite(coords).all() and np.all(coords>=0) and np.all(coords<=np.array(ORIGINAL_WH)),
                "A native coordinate is outside the original playfield")
        indices.append(i)
        past.append(coords[0]); pos.append(coords[1]); future.append(coords[2]); acts.append(word)
    indices=np.array(indices)
    pos,past,future=(np.stack(x) for x in (pos,past,future))
    acts=np.array(acts,dtype=np.int64)
    x=frames[indices]
    diff=np.abs(x.astype(np.int16)-frames[indices-1].astype(np.int16)).astype(np.uint8)
    selected_t=t[indices]
    data=dict(seed=seed,pixels=np.stack((x,diff),1),xy=pos,displacement=future-pos,previous_displacement=pos-past,
              action=direction(acts)*2+((acts&4)!=0),tick=selected_t,
              letty=np.zeros(len(selected_t),dtype=bool) if glyph_tick is None else (selected_t>=glyph_tick)&(selected_t<glyph_tick+384))
    data["proof"]=dict(role="train",seed=seed,host=stamp["host"],present_source_sha256=sha(transfer),
            registration_sha256=sha(registration),native_coordinate_sha256=sha(observer),
            raw_legacy_camera_sha256=sha(raw/"policy-trace.npz"),phase0_known_pure_four_of_four=len(indices),
            signed_camera_decisions=len(t),stage1_past_four_clock_cameras=int(pure_stage_grid.sum()),
            filtered_candidates=dict(reasons),late_4000=len(selected_t[selected_t>=4000]),
            glyph_confirmed_letty=witness,eligible_first_384_from_letty=int(data["letty"].sum()),
            original_terminal_stage1_tick=proof["stage1_native_ticks"],max_abs_native_displacement=float(abs(future-pos).max()))
    return data


class MotionHeads(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.visual=nn.Sequential(nn.Linear(width+18,64),nn.SiLU(),nn.Linear(64,2))
        self.action=nn.Sequential(nn.Linear(width+18,64),nn.SiLU(),nn.Linear(64,2))

    def forward(self, z, inputs):
        return self.visual(torch.cat((z,torch.zeros_like(inputs)),1)),self.action(torch.cat((z,inputs),1))


class FrozenReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.where=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,2))
        self.motion=MotionHeads()

    def forward(self, z, inputs):
        v,a=self.motion(z,inputs)
        return self.where(z).sigmoid(),v,a,None


class SpatialReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(2,12,5,stride=2,padding=2),nn.SiLU(),
                                   nn.Conv2d(12,20,3,stride=2,padding=1),nn.SiLU(),
                                   nn.Conv2d(20,24,3,padding=1),nn.SiLU())
        self.heat=nn.Conv2d(24,1,1)
        self.pool=nn.Sequential(nn.AdaptiveAvgPool2d((4,3)),nn.Flatten(),nn.Linear(288,128),nn.SiLU())
        self.motion=MotionHeads()
        yy,xx=torch.meshgrid((torch.arange(28)+.5)/28,(torch.arange(24)+.5)/24,indexing="ij")
        self.register_buffer("cell",torch.stack((xx.flatten(),yy.flatten()),1))

    def forward(self, image, inputs):
        fmap=self.encoder(image.float()/255.)
        logits=self.heat(fmap).flatten(1)
        p=logits.softmax(1)@self.cell
        v,a=self.motion(self.pool(fmap),inputs)
        return p,v,a,logits


def to_batch(data, device):
    for name in ("pixels","latent","xy","displacement","previous_displacement","action"):
        value=data[name]
        data[name]=torch.as_tensor(value,device=device)
    data["onehot"]=F.one_hot(data["action"].long(),18).float()


def fit(groups, key, device):
    initial=SEED+sum(r["seed"] for r in groups)
    torch.manual_seed(initial)
    rng=np.random.default_rng(initial)
    model=(FrozenReadout() if key=="latent" else SpatialReadout()).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.015)
    wh=torch.tensor(ORIGINAL_WH,device=device)
    trace=[]
    for step in range(1,UPDATES+1):
        features,actual,xy,dy=(torch.cat(v) for v in zip(*[
            [row[name][chosen] for name in (key,"onehot","xy","displacement")]
            for row in groups for chosen in [rng.integers(len(row["tick"]),size=PER_GROUP)]
        ],strict=True))
        wanted=xy/wh
        p,v,a,heat=model(features,actual)
        where=F.smooth_l1_loss(p,wanted,beta=.05)
        vis=F.smooth_l1_loss(v,dy/MOTION_UNIT,beta=.1)
        pair=F.smooth_l1_loss(a,dy/MOTION_UNIT,beta=.1)
        loss=4*where+vis+pair
        if heat is not None:
            bin_x=(wanted[:,0]*24).long().clamp(0,23)
            bin_y=(wanted[:,1]*28).long().clamp(0,27)
            loss=loss+.15*F.cross_entropy(heat,bin_y*24+bin_x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()
        if step in (1,UPDATES) or step%45==0:
            require(torch.isfinite(loss),"Navigation auxiliary optimizer became nonfinite")
            trace.append(dict(step=step,total=float(loss.detach()),position=float(where.detach()),
                              visual_motion=float(vis.detach()),visual_action_motion=float(pair.detach())))
    return model.eval(),trace


def motor_mean(groups):
    keys,target=(torch.cat([r[name] for r in groups]) for name in ("action","displacement"))
    pool=target.mean(0)
    values=[]
    for key in range(18):
        exact=target[keys==key]
        values.append(exact.mean(0) if len(exact) else pool)
    return torch.stack(values)


def errors(pred,actual):
    d=np.asarray(pred)-np.asarray(actual)
    return dict(x_axis_mae=float(np.abs(d[:,0]).mean()),y_axis_mae=float(np.abs(d[:,1]).mean()),
                mean_coordinate_mae=float(np.abs(d).mean()),mean_radial_error=float(np.linalg.norm(d,axis=1).mean()),
                radial_rmse=float(np.sqrt(np.square(d).sum(1).mean())))


def evaluation(row,latent,spatial,mean):
    result={}
    r=np.random.default_rng(SEED+row["seed"])
    perm=r.permutation(len(row["tick"]))
    directions=row["onehot"]
    arrays={}
    xy=row["xy"].cpu().numpy()
    d=row["displacement"].cpu().numpy()
    time=row["tick"]
    with torch.inference_mode():
        for name,model,key in (("frozen",latent,"latent"),("spatial",spatial,"pixels")):
            predictions=[]
            for j in range(0,len(xy),128):
                q=slice(j,j+128)
                z=row[key][q]
                p,v,a,_=model(z,directions[q])
                _,_,wrong,_=model(z,directions[perm[q]])
                predictions.append([x.cpu().numpy() for x in (p,v,a,wrong)])
            p,v,a,wrong=(np.concatenate(x) for x in zip(*predictions,strict=True))
            arrays[name]=dict(position=p*np.array(ORIGINAL_WH),visual_only=v*MOTION_UNIT,
                              visual_action=a*MOTION_UNIT,permuted_action=wrong*MOTION_UNIT)
        baselines=dict(zero=np.zeros_like(d),carried_native_past_motion=row["previous_displacement"].cpu().numpy(),
                       empirical_consumed_action_only=mean[row["action"]].cpu().numpy())
    for scope,use in (("all",np.ones(len(time),dtype=bool)),("late_4000",time>=4000),
                      ("first_384_from_verified_letty",row["letty"])):
        if not np.any(use):
            continue
        challenge=dict(rows=int(use.sum()),position={},displacement={name:errors(r[use],d[use]) for name,r in baselines.items()},
                       next_position={})
        for arm,p in arrays.items():
            challenge["position"][arm]=errors(p["position"][use],xy[use])
            for metric in ("visual_only","visual_action","permuted_action"):
                challenge["displacement"][arm+"_"+metric]=errors(p[metric][use],d[use])
                challenge["next_position"][arm+"_"+metric]=errors((p["position"]+p[metric])[use],(xy+d)[use])
        result[scope]=challenge
    return dict(seed=row["seed"],metrics=result)


def aggregate(rows):
    summary={}
    for scope in ("all","late_4000","first_384_from_verified_letty"):
        use=[r["metrics"][scope] for r in rows if scope in r["metrics"]]
        if not use:
            continue
        rng=np.random.default_rng(SEED)
        sampled=rng.integers(0,len(use),size=(12000,len(use)))
        out=dict(independent_originals=len(use),unique_decisions=sum(r["rows"] for r in use),results={})
        for target in ("position","displacement","next_position"):
            out["results"][target]={}
            for arm in use[0][target]:
                metrics={}
                for metric in use[0][target][arm]:
                    v=np.array([g[target][arm][metric] for g in use])
                    metrics[metric]=dict(equal_credit_mean=float(v.mean()),descriptive_credit_bootstrap_95=np.quantile(v[sampled].mean(1),[.025,.975]).tolist() if len(use)>1 else None)
                out["results"][target][arm]=metrics
        delta={}
        for arm in ("frozen","spatial"):
            decrease=np.array([g["displacement"][arm+"_visual_only"]["radial_rmse"]-
                               g["displacement"][arm+"_visual_action"]["radial_rmse"] for g in use])
            delta[arm]=dict(mean_rmse_decrease=float(decrease.mean()),better_originals=int((decrease>0).sum()),
                            paired_credit_bootstrap_95=np.quantile(decrease[sampled].mean(1),[.025,.975]).tolist() if len(use)>1 else None)
        out["consumed_action_ablation"]=delta
        summary[scope]=out
    return summary


def run(args):
    torch.set_num_threads(2)
    start=time.monotonic()
    device=torch.device(args.device)
    require(sha(args.parent)==PARENT and sha(args.g1/"fit.json")==G1 and sha(args.g1/"corrected-six-transfer.json")==CORRECTED,
            "An upstream original role or camera re-forward receipt changed")
    args.output.mkdir()
    g1=load(args.g1/"fit.json")
    corrected=load(args.g1/"corrected-six-transfer.json")
    receipts={r["seed"]:r for r in g1["primary_custody"]+g1["transfer_custody"]+corrected["source_originals"]}
    require(tuple(sorted(receipts))==SEEDS,"Original TRAIN roster changed")
    template_path=args.letty/"original-letty-camera-template.npz"
    template_receipt=args.letty/"camera-template-calibration.json"
    require(sha(template_receipt)==LETTY and sha(template_path)==load(template_receipt)["template_sha256"],"Original Letty visual witness changed")
    with np.load(template_path,allow_pickle=False) as template:
        templates=template["name"],template["tail"]
    studies=[args.pilot,args.expansion,args.transfer,args.corrected_pilot,args.corrected_extension]
    registered={}
    for study in studies:
        for lane in load(study/"protocol.json")["lanes"]:
            seed=lane["seed"]
            require(seed in SEEDS and seed not in registered and lane["role"]=="train","Unenrolled or duplicate original")
            registered[seed]=study
    require(tuple(sorted(registered))==SEEDS,"TRAIN roster incomplete")
    actor=torch.jit.load(str(args.parent),map_location=device).eval()
    rows=[]
    for seed in SEEDS:
        row=sources(registered[seed],receipts[seed],None,seed,templates)
        row["latent"],parity=encode(actor,row["pixels"],str(device))
        row["proof"]["frozen_feature_parity_error"]=parity
        to_batch(row,device)
        rows.append(row)
        print(json.dumps(dict(input_proof=row["proof"])),flush=True)
    visual=SpatialReadout()
    protocol=dict(role="original TRAIN credits only; no native deployment",source_g1_sha256=G1,source_corrected_sha256=CORRECTED,
                  code_sha256=sha(Path(__file__)),frozen_policy_sha256=PARENT,independent_originals=len(rows),
                  all_verified_motion_rows=sum(len(r["tick"]) for r in rows),held_fold_seeds=[list(SEEDS[i::FOLDS]) for i in range(FOLDS)],
                  native_camera="Causal legacy current and absolute prior four-tick difference, certified by original input and upstream actor re-forward.",
                  training_only_labels="Reimu x/y at t and t+4 are passive native sidecar labels. Stable controllable state0 from t-4 through t+4; no collision, respawn, active Bomb or impure command interval.",
                  action_ablation="Visual only and visual plus actually consumed direction and Focus. Same-size model heads. Future absolute position is estimated x/y + predicted displacement. Native previous displacement is reference only.",
                  four_tick_gate="Same full original recorded word for 4/4 t+1..t+4 consumed native slots, agreeing with requested and applied record.",
                  frozen_readout_parameters=sum(p.numel() for p in FrozenReadout().parameters()),
                  spatial_readout_parameters=sum(p.numel() for p in visual.parameters()),updates_per_fold_model=UPDATES,
                  image_phase_labels_unused_as_inputs=True,device=str(device))
    write(args.output/"protocol.json",protocol)
    print(json.dumps(protocol),flush=True)
    folds=[]
    for i in range(FOLDS):
        held=rows[i::FOLDS]
        group=[r for j,r in enumerate(rows) if j%FOLDS!=i]
        latent,lfit=fit(group,"latent",device)
        spatial,sfit=fit(group,"pixels",device)
        calibrated=motor_mean(group)
        result=[evaluation(row,latent,spatial,calibrated) for row in held]
        folds.append(dict(fold=i,trained_originals=[r["seed"] for r in group],tested_originals=[r["seed"] for r in held],
                          original_scores=result,optimizer_history=dict(frozen=lfit,spatial=sfit)))
        print(json.dumps(dict(fold=i,tested=folds[-1]["tested_originals"],all=aggregate(result)["all"])),flush=True)
    all_scores=[r for fold in folds for r in fold["original_scores"]]
    sample=aggregate(all_scores)
    latent,lfit=fit(rows,"latent",device)
    spatial,sfit=fit(rows,"pixels",device)
    artifact=args.output/"navigation-auxiliary.pt"
    torch.save(dict(frozen={k:v.cpu() for k,v in latent.state_dict().items()},spatial={k:v.cpu() for k,v in spatial.state_dict().items()}),artifact)
    write(args.output/"report.json",dict(role="TRAIN-only offline diagnostics",code_sha256=protocol["code_sha256"],
          source_audits=[r["proof"] for r in rows],protocol_sha256=sha(args.output/"protocol.json"),folds=folds,
          equal_original_summary=sample,held_out_actual_authentic_originals=len(all_scores),
          final_model_sha256=sha(artifact),full_train_logs=dict(frozen=lfit,spatial=sfit),
          elapsed_seconds=time.monotonic()-start,actor_deployments=0,policy_condition_changes=0))
    print(json.dumps(dict(final=sample,diagnostic_checkpoint=sha(artifact))),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","g1","pilot","expansion","transfer","corrected-pilot","corrected-extension","letty","output"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--device",default="cpu")
    run(parser.parse_args())
