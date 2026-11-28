"""Learn pre-contact risk from matched live TH07 color and grayscale camera inputs."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_contact_rgb_ladder import load
from scripts.fit_th07_focus_only import write
from scripts.score_th07_live_rgb_position_external import rows
from scripts.score_th07_ordinary_contact_training import events, qualified_ticks
from scripts.th07_retail_fragment_intake import PARENT, require, sha


HORIZONS = (32, 64)
MODES = ("intercept", "gray", "rgb")
UPDATES = 180
PER_ORIGINAL = 16
SEED = 21771244
DIAGNOSTIC = 21771241
NORMALIZED_WAVE = "fb6691ecb2e6619a3661df8ac04d5131836c722a8c9aeac5ad37dd0e13972c25"


def custody(source, item):
    filename = source/f"original-rgb-shadow-{item['seed']}.tar.zst"
    digests = {"protocol.json":"protocol_sha256", "physical-and-resource.json":"physical_sha256",
               "color-qualification.json":"color_sha256", filename.name:"archive_sha256"}
    for name,key in digests.items():
        require(sha(source/name)==item[key],f"Registered live source {item['seed']} changed: {name}")
    return filename


def archived(source, seed, name, expected=None, flat=False):
    member=name if flat else f"record/{seed}-parent/{name}"
    content = subprocess.check_output(["tar","-xOf",str(source),member])
    if expected:
        require(hashlib.sha256(content).hexdigest()==expected,f"Live original artifact differs: {name}")
    return content


def native_state(row):
    return (int(row["stage"])==1 and int(row["tick"])==int(row["stageclock"]) and int(row["flags"])&4
            and int(row["retry"])==int(row["continues"])==0 and int(row["rank"])==1)


def admit(source,item):
    seed=item["seed"]
    if not item.get("normalized_wave"):
        archive=custody(source,item)
        reg,color,phys=[load(source/name) for name in ("protocol.json","color-qualification.json","physical-and-resource.json")]
        return archive,source,reg,color,phys
    case=f"{seed}-parent"
    normalized=source/"normalized"/case
    archive=source/"source-bundles"/f"{case}.tar.zst"
    transfer=source/"raw"/case/"source-transfer.json"
    for p,key in ((source/"protocol.json","protocol_sha256"),(archive,"archive_sha256"),(transfer,"transfer_sha256"),
                  (normalized/"admission.json","physical_sha256"),(normalized/"color-qualification.json","color_sha256")):
        require(sha(p)==item[key],f"Independently signed wave case changed: {seed} {p.name}")
    require(item["protocol_sha256"]==NORMALIZED_WAVE and item["risk_role"]=="train","Unexpected native RGB registration")
    reg,color,admission,transfer_data=[load(p) for p in (source/"protocol.json",normalized/"color-qualification.json",normalized/"admission.json",transfer)]
    require(admission["eligible"] and admission["color_source_checked"] and admission["original_native_gate_passed"]
            and admission["role"]=="train" and admission["seed"]==seed and admission["actor_sha256"]==PARENT
            and admission["source_sha256"]==item["transfer_sha256"] and transfer_data["source_bundle_sha256"]==item["archive_sha256"]
            and admission["protocol_sha256"]==transfer_data["protocol_sha256"]==NORMALIZED_WAVE
            and admission["normalized_sha256"]==color["outputs_sha256"],"The technical parent or native/visual wave gate failed")
    verification=json.loads(archived(archive,seed,"verified.json",transfer_data["member_sha256"]["verified.json"],flat=True))
    require(verification["passed"] and verification["seed"]==seed and verification["sha256"]==PARENT and verification["role"]=="train"
            and verification["actions"]==admission["matched_policy_windows"]==color["accepted_rows"],"Native ordinary endpoint verification changed")
    phys=dict(source_seed=seed,continues=0,qualifies_as_100pct_of_sampled=True,upstream_verifier_pass=True)
    return archive,normalized,reg,color,phys


def load_source(data, item, *, with_images=True, include_history_custody=False):
    source = data/item["study"]
    seed = item["seed"]
    archive,normalized,reg,color,phys=admit(source,item)
    flat=bool(item.get("normalized_wave"))
    entrant = [r for r in reg["lanes"] if r["seed"]==seed]
    require(len(entrant)==1 and entrant[0]["role"]=="train" and entrant[0]["sha256"]==PARENT and entrant[0]["native_rank"]==1
            and reg["actor_sha256"]==PARENT and reg["role"]=="train" and phys["source_seed"]==seed and phys["continues"]==0,
            "Original registered source lineage, role or title differs")
    strict = phys["qualifies_as_100pct_of_sampled"] and phys["upstream_verifier_pass"]
    role = item["risk_role"]
    require((role=="train" and seed!=DIAGNOSTIC and strict) or (role=="diagnostic" and seed==DIAGNOSTIC and not strict),
            "A source is assigned to an invalid risk-fit disposition")
    native = rows(archived(archive,seed,"native-input.csv",color["native_log_sha256"],flat))
    contact = archived(archive,seed,"contact-observer/original-contact.csv",color["sensor_sha256"],flat)
    slots = list(struct.iter_unpack("<HH",archived(archive,seed,"record-stage1.bin",flat=flat)[44:]))
    with TemporaryDirectory() as directory:
        sensor=Path(directory)/"original-contact.csv"
        sensor.write_bytes(contact)
        clock,ambiguous,_=qualified_ticks(sensor,slots)
    active = {int(row["tick"]) for row in native if native_state(row)}
    native_ns = np.array([int(row["ns"]) for row in native])
    require((np.diff(native_ns)>=0).all(),"Native camera witness chronology reversed")
    contact_ticks = {r["contact_tick"] for r in events(clock)}
    raw_tape = archived(archive,seed,"policy-trace.npz",color["policy_trace_sha256"],flat)
    with np.load(io.BytesIO(raw_tape),allow_pickle=False) as original:
        gray, tick, stamp = [original[k] for k in ("frames","native_tick","camera_ns")]
    aligned = normalized/"aligned-rgb96-and-xy.npz"
    require(sha(aligned)==color["outputs_sha256"][aligned.name],"Aligned color bytes changed")
    with np.load(aligned,allow_pickle=False) as original:
        require(np.array_equal(original["native_tick"],tick) and np.array_equal(original["camera_ns"],stamp),"Camera timestamps differ")
        rgb, stage, state, word, has_causal, causal_ns, player_xy = [original[k] for k in
            ("rgb","stage","player_state","native_word","source_xy_valid","source_xy_end_ns","source_xy")]
    count = len(tick)
    require(np.all(np.diff(tick)>0) and np.all(np.diff(stamp)>0) and rgb.shape==(count,3,112,96) and rgb.dtype==np.uint8
            and gray.shape==(count,112,96) and gray.dtype==np.uint8 and np.all(causal_ns[has_causal]<=stamp[has_causal])
            and count==color["accepted_rows"]==color["matched_gray_sha256_count"]==color["matched_native_record_word_tick"]
            and count==color["matched_policy_packet_timestamps"] and int(has_causal.sum())==color["source_xy_pre_camera_causal_count"],
            "Original color/gray provenance, crop, player state or causal timing differs")
    anchors = np.searchsorted(native_ns,stamp,side="right")-1
    exclusions=Counter()
    known_anchor=np.ones(count,dtype=bool)
    for i,t in enumerate(tick):
        j=anchors[i]
        if j<0 or t!=int(native[j]["tick"]) or word[i]!=int(native[j]["word"]) or not native_state(native[j]):
            known_anchor[i]=False
    kept,labels,event_ids = [],[],[]
    ordered_contacts=sorted(contact_ticks)
    for i,t in enumerate(tick):
        if i==0 or stage[i]!=1 or stage[i-1]!=1 or tick[i-1]!=t-4:
            exclusions["missing_exact_prior_camera"]+=1
            continue
        if not all(known_anchor[i-1:i+1]):
            exclusions["camera_not_bound_to_exact_playable_native_word"]+=1
            continue
        if not has_causal[i] or state[i]!=0 or t not in clock or clock[t]["state"]!=0 or clock[t]["bomb_active"]:
            exclusions["current_native_state_not_proven_actionable"]+=1
            continue
        # All 64 future ticks are needed even when a collision occurs sooner. This keeps
        # both horizons on the same denominator and guards against terminal truncation.
        future = range(t+1,t+65)
        if any(s not in clock or s not in active for s in future):
            exclusions["incomplete_future_native_stage_one_record"]+=1
            continue
        upcoming=next((e for e in ordered_contacts if e>t),None)
        # An unresolved entry into state 2 cannot be interpreted as a negative label.
        if any(clock[s-1]["state"]!=2 and clock[s]["state"]==2 and s not in contact_ticks for s in future):
            exclusions["ambiguous_future_contact_state_without_original_event_bit"]+=1
            continue
        kept.append(i)
        labels.append([upcoming is not None and upcoming-t<=horizon for horizon in HORIZONS])
        event_ids.append(upcoming if upcoming is not None and upcoming-t<=64 else -1)
    ix=np.asarray(kept,np.int64)
    require(len(ix)>0,"Source has zero complete physically witnessed risk targets")
    y=np.asarray(labels,np.float32)
    audit=dict(seed=seed,risk_role=role,protocol_sha256=item["protocol_sha256"], archive_sha256=item["archive_sha256"],
               color_sha256=item["color_sha256"],physical_sha256=item["physical_sha256"],
               host=entrant[0]["host"],transfer_sha256=item.get("transfer_sha256"),
               native_strict_complete=bool(strict),raw_camera_rows=count,eligible=len(ix),native_clock_conflicts=ambiguous,
               excluded=dict(exclusions),positive_counts=y.sum(0).astype(int).tolist(),physical_contact_ticks=ordered_contacts,
               eligible_contact_counts=[len(set(np.asarray(event_ids)[y[:,j]==1])) for j in range(2)],
               label_sha256=hashlib.sha256(np.column_stack((tick[ix],y.astype(np.int64),event_ids)).tobytes()).hexdigest())
    sample = dict(seed=seed,role=role,audit=audit,tick=tick[ix],event=np.array(event_ids),y=torch.from_numpy(y),xy=player_xy[ix])
    if with_images:
        sample.update(rgb=pairs(rgb,ix),gray=pairs(gray[:,None],ix))
    if include_history_custody:
        sample["history_custody"]=dict(rgb=rgb,gray=gray,clock=clock,native_playable_ticks=active,
            capture_tick=tick,capture_ns=stamp,stage=stage,capture_playable=known_anchor,
            capture_reference=aligned.relative_to(data).as_posix(),capture_reference_sha256=color["outputs_sha256"][aligned.name])
    return sample


def pairs(frames, ix):
    now=frames[ix]
    difference=np.abs(now.astype(np.int16)-frames[ix-1]).astype(np.uint8)
    return torch.from_numpy(np.stack((now,difference), axis=1))


class CameraRisk(nn.Module):
    def __init__(self):
        super().__init__()
        self.image=nn.Sequential(nn.Conv2d(6,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),
                                 nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU(),
                                 nn.Conv2d(24,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),nn.AdaptiveAvgPool2d((4,3)))
        self.readout=nn.Sequential(nn.Flatten(),nn.Linear(32*4*3,32),nn.SiLU(),nn.Dropout(.15),nn.Linear(32,2))

    def forward(self, x):
        expanded=x.float().div(255).expand(-1,-1,3,-1,-1).flatten(1,2)
        return self.readout(self.image(expanded))


def probabilities(logits):
    raw=logits.sigmoid()
    return torch.column_stack((raw[:,0],raw[:,0]+(1-raw[:,0])*raw[:,1]))


def fit(sources, mode, device):
    fold_seed=SEED+sum(r["seed"] for r in sources)
    torch.manual_seed(fold_seed)
    rng=np.random.default_rng(fold_seed)
    labels=torch.cat([r["y"] for r in sources])
    require(labels[:,0].sum()>0 and (labels[:,1]-labels[:,0]).sum()>0 and (labels[:,1]==0).sum()>0,
            "The original training fold lacks both hazard intervals or background")
    if mode=="intercept":
        return torch.stack([(r["y"].sum(0)+.5)/(len(r["y"])+1) for r in sources]).mean(0),[]
    model=CameraRisk().to(device)
    optimizer=torch.optim.AdamW(model.parameters(), lr=.001,weight_decay=.03)
    data=[(r[mode].to(device),r["y"].to(device)) for r in sources]
    trace=[]
    for step in range(1,UPDATES+1):
        ix=[rng.integers(len(y),size=PER_ORIGINAL) for _,y in data]
        x=torch.cat([f[j] for (f,_),j in zip(data,ix,strict=True)])
        y=torch.cat([v[j] for (_,v),j in zip(data,ix,strict=True)])
        logistic=model(x)
        nll=F.binary_cross_entropy_with_logits(logistic,y,reduction="none")
        loss=(nll[:,0]+(1-y[:,0])*nll[:,1]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()
        if step==1 or step%60==0:
            require(torch.isfinite(loss),"Native risk fit became nonfinite")
            trace.append(dict(update=step,loss=float(loss.detach())))
    return model.eval(),trace


def measure(p,y,tick,event,horizon):
    positive=y==1
    n=int(positive.sum())
    p=np.clip(np.asarray(p,dtype=np.float64),1e-9,1-1e-9)
    nll=-(y*np.log(p)+(1-y)*np.log1p(-p))
    auc=ap=None
    if 0<n<len(y):
        order=np.argsort(-p,kind="stable")
        endpoints=np.flatnonzero(np.r_[p[order[:-1]]!=p[order[1:]],True])
        hits=np.cumsum(positive[order])[endpoints]
        group_pos=np.diff(np.r_[0,hits])
        group_neg=np.diff(np.r_[-1,endpoints])-group_pos
        negatives=len(y)-n
        auc=float((group_pos*(negatives-group_neg.cumsum()+.5*group_neg)).sum()/(n*negatives))
        ap=float((group_pos*hits/(endpoints+1)).sum()/n)
    hit_events=[]
    for limit in (.05,.10,.20):
        hits=[]
        for e in sorted(set(event[positive])):
            marks=tick[positive & (event==e) & (p>=limit)]
            if len(marks):
                hits.append(int(e-marks.min()))
        hit_events.append(dict(threshold=limit,events_detected=len(hits),early_leads_native_ticks=hits,
                               positive_decisions=n,background_above=int(((p>=limit)&~positive).sum()),background_decisions=len(y)-n))
    return dict(horizon_native_ticks=horizon,nll=float(nll.mean()),brier=float(np.mean((p-y)**2)),auroc=auc,average_precision=ap,
                observed_rate=float(y.mean()),mean_probability=float(p.mean()),eligible_contact_events=len(set(event[positive])),fixed_thresholds=hit_events)


def evaluate(model, mode, sample, device):
    if mode=="intercept":
        return model.expand(len(sample["y"]),-1).numpy()
    with torch.inference_mode():
        return torch.cat([probabilities(model(x.to(device))).cpu() for x in sample[mode].split(64)]).numpy()


def run(args):
    require(sha(args.roster)==args.roster_sha256,"The original role and source manifest differs")
    roster=load(args.roster)
    items=roster["cases"]
    require(len(items)==len({r["seed"] for r in items}) and len(items)==len({r["archive_sha256"] for r in items}),
            "The risk cohort duplicates an original source")
    original_train=sorted(r["seed"] for r in items if r["risk_role"]=="train")
    held=[r["seed"] for r in items if r["risk_role"]=="diagnostic"]
    require(held==[DIAGNOSTIC] and ((args.engineering and original_train==[21771242])
            or (not args.engineering and len(original_train)>=4)),"Need the two-source engineering cohort or four strict independent TRAIN originals")
    device=torch.device(args.device)
    torch.set_num_threads(2)
    started=time.monotonic()
    data={r["seed"]:load_source(args.source_root,r) for r in items}
    protocol=dict(role="TRAIN-only offline camera risk probe; timing-failed original 241 is diagnostic only",roster_sha256=args.roster_sha256,
                  proposal=roster["protocol"],engineering=args.engineering,models=list(MODES),updates=UPDATES,
                  model_parameters=sum(p.numel() for p in CameraRisk().parameters()),device=str(device),horizons=list(HORIZONS),
                  original_holdout="whole independent origins among TRAIN; 241 external and never fitted",
                  capture_inputs="same actual gray/RGB96 current frame and absolute t minus t−4 difference; no positions, actions or native flags are model inputs",
                  targets="same state0, no-active-Bomb risk set; independently consumed-clock physically observed 0-to-2 onset in complete next 64 ticks; earliest onset determines both targets",
                  code_sha256=sha(Path(__file__)),native_integration=False)
    args.output.mkdir()
    write(args.output/"protocol.json",protocol)
    for row in data.values():
        print(json.dumps(row["audit"]),flush=True)
    folds={}
    final={}
    all_predictions={}
    for target in (() if args.engineering else tuple(original_train))+(DIAGNOSTIC,):
        sample=data[target]
        training=[data[k] for k in original_train if k!=target]
        row={}
        all_predictions[f"{target}_tick"]=sample["tick"]
        all_predictions[f"{target}_y"]=sample["y"].numpy()
        all_predictions[f"{target}_event"]=sample["event"]
        for mode in MODES:
            model,optimizer=fit(training,mode,device)
            predicted=evaluate(model,mode,sample,device)
            row[mode]=dict(optimizer=optimizer,scores={str(h):measure(predicted[:,j],sample["y"][:,j].numpy(),sample["tick"],sample["event"],h)
                                                       for j,h in enumerate(HORIZONS)})
            all_predictions[f"{target}_{mode}"]=predicted
            if target==DIAGNOSTIC:
                final[mode]=model if mode=="intercept" else {k:v.cpu() for k,v in model.state_dict().items()}
        folds[str(target)]=dict(train_seeds=[r["seed"] for r in training],evaluation_role="external diagnostic" if target==DIAGNOSTIC else "held TRAIN origin",arms=row)
        print(json.dumps({target:folds[str(target)]}),flush=True)
    output=args.output/"matched-risk-probes.pt"
    predictions=args.output/"held-physical-probabilities.npz"
    torch.save(final,output)
    np.savez_compressed(predictions,**all_predictions)
    macro={}
    if not args.engineering:
        for h in HORIZONS:
            macro[str(h)]={}
            for metric in ("nll","brier","auroc","average_precision"):
                scores={mode:[folds[str(seed)]["arms"][mode]["scores"][str(h)][metric] for seed in original_train] for mode in MODES}
                keep=[i for i in range(len(original_train)) if all(scores[mode][i] is not None for mode in MODES)]
                if not keep:
                    continue
                means={mode:float(np.mean([scores[mode][i] for i in keep])) for mode in MODES}
                paired=np.asarray([scores["rgb"][i]-scores["gray"][i] for i in keep])
                samples=np.random.default_rng(SEED).integers(0,len(paired),size=(12000,len(paired)))
                macro[str(h)][metric]=dict(credit_means=means,paired_origins=len(keep),rgb_minus_gray=float(paired.mean()),
                                             paired_credit_bootstrap_95=np.quantile(paired[samples].mean(1), [.025,.975]).tolist() if len(keep)>1 else None)
    report=dict(protocol=protocol,source_admission=[r["audit"] for r in data.values()],folds=folds,train_origin_macro=macro,
                checkpoint_sha256=sha(output),predictions_sha256=sha(predictions),elapsed_seconds=time.monotonic()-started,
                live_controls=0,held_repository_subjects_used=0)
    write(args.output/"report.json",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("source-root","roster","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--roster-sha256",required=True)
    cli.add_argument("--engineering",action="store_true")
    cli.add_argument("--device",default="cpu")
    run(cli.parse_args())
