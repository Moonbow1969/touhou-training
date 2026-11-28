"""Compare current-contact vision across time interval, resolution and color on true TH07 replay."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import struct
import tarfile
import time
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_current_contact import FALSE_LIMIT, active_ticks, calibrated, known_contact
from scripts.fit_th07_focus_only import write
from scripts.score_th07_ordinary_contact_training import FIELDS, events, qualified_ticks
from scripts.th07_retail_fragment_intake import DATA, GAME, PARENT, require, sha


NATIVE_SHAPE = (448,384,3)
DECISION_GRID = 4
WINDOW_RADIUS = 24
DEADLINES = (8,10)
UPDATES = 120
PER_CLASS_SOURCE = 6
SEED = 21770960
EXPECTED = (21770621,21770622,21770626)
VIEWS = {"low_gray4":(4,"low_gray"),"low_gray1":(1,"low_gray"),
         "native_gray4":(4,"native_gray"),"native_gray1":(1,"native_gray"),
         "native_rgb4":(4,"rgb"),"native_rgb1":(1,"rgb")}


def load(path):
    return json.loads(path.read_bytes())


def digest(content):
    return hashlib.sha256(content).hexdigest()


def csv_rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def fields(row, names=FIELDS):
    return tuple(float(row[n]) for n in names)


def archive_bytes(path, expected):
    result = {}
    with tarfile.open(path,"r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            require(member.name not in result and member.name in expected, "Unexpected or repeated original replay archive member")
            raw = archive.extractfile(member).read()
            require(digest(raw)==expected[member.name], f"Original replay archive member changed: {member.name}")
            result[member.name] = raw
    require(set(result)==set(expected), "Missing original replay archive members")
    return result


def playback_rows(source, slots):
    candidates = defaultdict(set)
    for row in csv_rows(source):
        t = int(row["tick"])
        if not 2<=t<len(slots) or int(row["stageclock"])!=t:
            continue
        previous_word, event = slots[t-1]
        if fields(row,("word","previous","slot_event"))!=(previous_word,slots[t-2][0],event):
            continue
        candidates[t].add(fields(row))
    return {t:dict(zip(FIELDS,next(iter(values)),strict=True)) for t,values in candidates.items() if len(values)==1}


def unique_alignment(playback, original):
    same = ("x","y","state","respawn_countdown","lives","bombs","misses","border","bomb_active")
    keys = ("word","previous","slot_event")
    compared = {}
    for name, columns in (("keys",keys),("state",same)):
        compared[name]={}
        for lag in (0,1):
            available=[k for k in range(64,1025) if k in playback and k-lag in original]
            compared[name][str(lag)]=dict(n=len(available),
                       exact=sum(fields(playback[k],columns)==fields(original[k-lag],columns) for k in available))
    for name,lag in (("keys",1),("state",0)):
        matched, alternative = [compared[name][str(i)] for i in (lag,1-lag)]
        require(matched["n"]>=900 and matched["exact"]==matched["n"] and alternative["exact"]<alternative["n"],
                "Original inputs and state do not have a unique early replay-clock match")
    return same,keys,compared


def camera_frames(files,index,playback,original,columns,keys):
    records = {int(r["index"]):r for r in csv_rows(files["replay/camera-index.csv"])}
    gates = {int(r["index"]):r for r in csv_rows(files["replay/camera-gates.csv"]) if int(r["post_same"])}
    require(len(index)==len(records)==len(gates) and len({r["tick"] for r in index})==len(index),
            "Original window has duplicate clocks or a missing accepted read")
    cursor=0
    values={}
    for signed in sorted(index,key=lambda x:x["offset"]):
        i,t = signed["index"],signed["tick"]
        frame,gate = records[i],gates[i]
        off,end = signed["offset"],signed["offset"]+signed["length"]
        physical = [int(gate[k]) for k in ("pre_start","pre_end","camera_start","camera_end","post_end")]
        require(off==cursor==int(frame["offset"]) and signed["length"]==int(frame["bytes"]) and end>off
                and signed["file"]=="replay/rgb.z" and int(gate["tick"])==t and physical==sorted(physical)
                and signed["physical_capture_ns"]==physical[2:4], "Original RGB packet or coherent clock bracket differs")
        cursor=end
        payload=zlib.decompress(files["replay/rgb.z"][off:end])
        require(len(payload)==int(np.prod(NATIVE_SHAPE)) and digest(payload)==signed["sha256"],
                "Decoded original RGB pixel SHA changed")
        qualified=(t in playback and t in original and t-1 in original and
             fields(playback[t],columns)==fields(original[t],columns) and
             fields(playback[t],keys)==fields(original[t-1],keys) and
             fields(gate,("x","y","state","lives","bombs"))==fields(original[t],("x","y","state","lives","bombs")) and
             fields(gate,("word","previous"))==fields(playback[t],("word","previous")))
        require(bool(qualified)==signed["valid"], "Independent native/frame alignment differs from the signed original certificate")
        if qualified:
            values[t]=np.frombuffer(payload,np.uint8).reshape(NATIVE_SHAPE)
    require(cursor==len(files["replay/rgb.z"]), "Original RGB stream has unindexed bytes")
    return values


def gray(a):
    r,g,b = a.transpose(2,0,1).astype("uint32")
    return ((19595*r+38470*g+7471*b+32768)>>16).astype(np.uint8)


def quarter(a):
    grouped = a.reshape(112,4,96,4).astype("uint32")
    return ((((grouped.sum(3)+2)//4).sum(1)+2)//4).astype(np.uint8)


def source(study, expected_verifier, expected_custody, expected_original_slot, pilot, expansion):
    registration,custody,verified,index = [study/name for name in ("registration.json","source-custody.json","verified.json","frame-index.json")]
    require(sha(verified)==expected_verifier and sha(custody)==expected_custody,
            "Independently released replay custody changed")
    reg,seal,result,table = [load(p) for p in (registration,custody,verified,index)]
    require(reg["source_role"]==result["source_role"]=="train" and reg["role"]==result["measurement_role"]=="engineering"
            and reg["seed"]==result["source_seed"]==expected_original_slot and reg["source_id"]==expected_original_slot
            and reg["exe_sha256"]==result["game_build_sha256"]==GAME and reg["data_sha256"]==DATA
            and reg["source_actor"]==PARENT and result["reader_exit"]==0 and result["calibrated"],
            "Wrong original Game Start, playback measurement role or frozen actor")
    packet=study/"source.tar.gz"
    require(sha(registration)==seal["registration_sha256"] and sha(index)==result["frame_index_sha256"] and
            sha(packet)==seal["source_sha256"]==result["source_archive_sha256"],"Verified camera artifact changed")
    files=archive_bytes(packet,seal["members"])
    original=pilot if reg["seed"] in (21770621,21770622) else expansion
    frame_dir=original/"raw"/f'{reg["seed"]}-parent'
    origin_sidecar=frame_dir/"contact-observer"/"original-contact.csv"
    for path,key in ((original/"protocol.json","prior_protocol_sha256"),(frame_dir/"verified.json","native_original_receipt_sha256"),
                     (frame_dir/"official-policy.rpy","replay_sha256"),(frame_dir/"record-stage1.bin","stage1_record_sha256"),
                     (origin_sidecar,"original_contact_sha256"),(frame_dir/"native-input.csv","original_inputs_sha256")):
        require(sha(path)==reg[key],f"Restaged replay differs from archived original {path.name}")
    old=load(frame_dir/"verified.json")
    require(old["passed"] and old["seed"]==reg["seed"] and old["role"]=="train" and old["sha256"]==PARENT and old["native_rank"]==1,
            "Replayed input did not come from the enrolled ordinary Normal TRAIN credit")
    slots=list(struct.iter_unpack("<HH",(frame_dir/"record-stage1.bin").read_bytes()[44:]))
    original_clock, conflicts, _ = qualified_ticks(origin_sidecar,slots)
    replay=playback_rows(files["replay/native-state.csv"],slots)
    columns,keys,aligned=unique_alignment(replay,original_clock)
    published = result["unique_original_alignment"]
    require(all(aligned[name][lag]["n"]<=published[name][lag]["n"] for name in aligned for lag in ("0","1"))
            and all(published[name][lag]["n"]==published[name][lag]["exact"] for name,lag in (("keys","1"),("state","0"))),
            "Original replay clock calibration disagrees with the independently released lag certification")
    frames=camera_frames(files,table,replay,original_clock,columns,keys)
    require(len(frames)==result["eligible_rgb_frames"] and len(table)==result["accepted_physical_rgb_frames"],"Original frame receipt count changed")
    true=events(original_clock)
    native_events=[r for r in true if r["contact_tick"] in reg["original_contact_ticks"]]
    require(len(native_events)==len(reg["original_contact_ticks"])==3,"Missing uniquely witnessed original contact")
    contact_by_tick=active_ticks(original_clock,native_events)
    images={mode:[] for mode in VIEWS}
    native_gray={t:gray(pixels) for t,pixels in frames.items()}
    low={t:quarter(pixels) for t,pixels in native_gray.items()}
    data_by_size=dict(low_gray=low,native_gray=native_gray,rgb=frames)
    y,native_state,ticks,contact,bg, omissions,duplicates=[],[],[],[],[],[],[]
    visited=set()
    windows=sorted(result["windows"],key=lambda window:window["center"])
    require({r["center"] for r in windows if r["kind"]=="contact"}==set(reg["original_contact_ticks"]) and
            {r["center"] for r in windows if r["kind"]=="control"}==set(reg["control_centers"]),
            "Original contact or control enrollment changed")
    for window in windows:
        center=window["center"]
        require(window["original_and_replay_center_verified"] and
                all(center+d in replay and center+d in original_clock and
                    fields(replay[center+d],columns)==fields(original_clock[center+d],columns) for d in (-1,0,15)),
                "Evidence for the original window center and outcome does not align")
        if window["kind"]=="contact":
            require(original_clock[center-1]["state"]==0 and original_clock[center]["state"]==2
                    and original_clock[center]["respawn_countdown"]>0 and slots[center][1]&2
                    and slots[center+15][1]&4 and original_clock[center+15]["misses"]==original_clock[center]["misses"]+1,
                    "True contact center or subsequent commitment no longer independently verified")
        for t in range(center-WINDOW_RADIUS,center+WINDOW_RADIUS+1):
            if t%DECISION_GRID:
                continue
            if t in visited:
                duplicates.append(t)
                continue
            visited.add(t)
            missing=[k for k in (t,t-1,t-4) if k not in frames]
            if missing:
                omissions.append(dict(tick=t,window_center=center,missing_original_frame_clocks=missing))
                continue
            label,event,reason=known_contact(t,original_clock,contact_by_tick)
            if label<0:
                omissions.append(dict(tick=t,window_center=center,reason=reason))
                continue
            for mode,(period,plane) in VIEWS.items():
                chosen=data_by_size[plane]
                if plane=="rgb":
                    images[mode].append(np.stack((chosen[t-period].transpose(2,0,1),chosen[t].transpose(2,0,1))))
                else:
                    images[mode].append(np.stack((chosen[t-period][None],chosen[t][None])))
            y.append(label); native_state.append(int(original_clock[t]["state"])); ticks.append(t); contact.append(event); bg.append(window["kind"]=="control")
    result=dict(seed=reg["seed"],y=np.asarray(y,dtype=np.int8),state=np.asarray(native_state),ticks=np.asarray(ticks),
                contacts=np.asarray(contact),registered_controls=np.asarray(bg),onsets=native_events)
    result["views"]={mode:torch.from_numpy(np.stack(rows)) for mode,rows in images.items()}
    result["custody"]=dict(source_seed=reg["seed"],role="original TRAIN; playback capture engineering",
           sealed_frame_index_sha256=sha(index),source_archive_sha256=sha(packet),source_custody_sha256=sha(custody),verifier_sha256=sha(verified),
           enrollment_sha256=sha(registration),positive_actionable=int(np.sum(result["y"]==1)),
           known_negatives=int(np.sum(result["y"]==0)),retained_decision_clocks=list(map(int,ticks)),
           all_sampled_rgb_frames=len(table),distinct_rgb_sha256=len({v["sha256"] for v in table}),matched_registered_contacts=reg["original_contact_ticks"],
           control_center_states={str(w["center"]):int(original_clock[w["center"]]["state"]) for w in windows if w["kind"]=="control"},
           omitted_grid_clocks=omissions,excluded_duplicate_clocks=duplicates,original_direct_conflicts=conflicts,
           exact_calibration=aligned, published_partial_record_calibration=published)
    return result


class SameCapacityTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=nn.Conv3d(3,8,(2,5,5),stride=(1,4,4),padding=(0,2,2))
        self.spatial=nn.Sequential(nn.SiLU(),nn.Conv2d(8,12,3,stride=2,padding=1),nn.SiLU(),
                                   nn.Conv2d(12,16,3,stride=2,padding=1),nn.SiLU())
        self.readout=nn.Linear(80,1)

    def forward(self,image):
        # All color arms have three channels. Gray repeats one physical derived channel.
        pixel=image.transpose(1,2).float()/255
        z=self.spatial(self.temporal(pixel.expand(-1,3,-1,-1,-1)).squeeze(2))
        return self.readout(torch.cat((F.adaptive_avg_pool2d(z,(2,2)).flatten(1),z.amax((2,3))),1))[:,0]


def fit(sources, mode, device):
    train_ids=[g["seed"] for g in sources]
    seed=SEED+sum(train_ids)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=SameCapacityTemporal().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.03)
    images=[r["views"][mode].to(device) for r in sources]
    sample=[[np.flatnonzero(r["y"]==k) for k in (0,1)] for r in sources]
    trace=[]
    for step in range(1,UPDATES+1):
        x=torch.cat([torch.cat([v[rng.choice(i,PER_CLASS_SOURCE,replace=True)] for i in group])
                     for v,group in zip(images,sample,strict=True)])
        y=torch.arange(2,device=device).float().repeat_interleave(PER_CLASS_SOURCE).repeat(len(sources))
        loss=F.binary_cross_entropy_with_logits(model(x),y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (1,UPDATES) or step%30==0:
            require(torch.isfinite(loss),"A matched camera-view fit became nonfinite")
            trace.append(dict(update=step,balanced_bce=float(loss.detach())))
    return model.eval(),trace


def infer(model,images,device):
    with torch.inference_mode():
        return np.concatenate([model(x.to(device)).double().sigmoid().cpu().numpy() for x in images.split(48)])


def auc(pos,neg):
    if not len(pos) or not len(neg):
        return None
    order=pos[:,None]-neg[None,:]
    return float(((order>0)+.5*(order==0)).mean())


def score(row, probability, gate):
    y=row["y"]
    request=probability>=gate["threshold"]
    knownneg=y==0
    state0=knownneg&(row["state"]==0)
    control=knownneg&row["registered_controls"]
    events_result=[]
    for event in row["onsets"]:
        center=event["contact_tick"]
        exposed=row["contacts"]==center
        next_call=row["ticks"][exposed&request]-center
        delay=int(next_call.min()) if len(next_call) else None
        events_result.append(dict(native_contact_tick=center,first_detected_native_delay=delay,bombs_at_contact=int(event["bombs_at_contact"]),
              response_camera_offsets=(row["ticks"][exposed]-center).tolist(),
              **{f"eligible_by_{k}":bool(np.any(row["ticks"][exposed]-center<=k)) for k in DEADLINES},
              **{f"detected_by_{k}":bool(delay is not None and delay<=k) for k in DEADLINES}))
    return dict(source_seed=row["seed"],threshold=gate,false_requests=int((knownneg&request).sum()),known_decisions=len(y),
                matched_negatives=int(knownneg.sum()),state0_negatives=int(state0.sum()),state0_false_requests=int((state0&request).sum()),
                fixed_background_negatives=int(control.sum()),fixed_background_false_requests=int((control&request).sum()),
                positive_rows=int((y==1).sum()),auc=auc(probability[y==1],probability[knownneg]),
                auc_vs_state0=auc(probability[y==1],probability[state0]),events=events_result,
                per_decision=[dict(native_tick=int(t),state=int(s),truth=int(label),in_control=bool(b),score=float(p),requested=bool(v))
                              for t,s,label,b,p,v in zip(row["ticks"],row["state"],y,row["registered_controls"],probability,request,strict=True)])


def wilson(count,n):
    if not n:
        return None
    p=count/n; z=1.959964; denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [float(max(0,center-half)),float(min(1,center+half))]


def summarize(scores):
    report={}
    boot=np.random.default_rng(SEED).integers(0,len(scores),size=(20000,len(scores)))
    for scope,fp,confidence_population in (("all_sampled_decisions","false_requests","known_decisions"),
                                            ("all_negative_samples","false_requests","matched_negatives"),
                                            ("actionable_state0_controls","state0_false_requests","state0_negatives"),
                                            ("fixed_background_controls","fixed_background_false_requests","fixed_background_negatives")):
        x=np.array([row[fp] for row in scores]); n=np.array([row[confidence_population] for row in scores])
        resampled=n[boot].sum(1); vals=x[boot].sum(1)[resampled>0]/resampled[resampled>0]
        report[scope]=dict(false_requests=int(x.sum()),decisions=int(n.sum()),point_request_probability=float(x.sum()/n.sum()) if n.sum() else None,
                           descriptive_credit_bootstrap_95=np.quantile(vals,[.025,.975]).tolist() if len(vals) else None,
                           iid_wilson_95_reference_only=wilson(int(x.sum()),int(n.sum())))
    event=[e for row in scores for e in row["events"]]
    detection={str(k):dict(detected=sum(e[f"detected_by_{k}"] for e in event), eligible=sum(e[f"eligible_by_{k}"] for e in event),
                           all_native_events=len(event),iid_wilson_95_reference_only=wilson(sum(e[f"detected_by_{k}"] for e in event),len(event)))
               for k in DEADLINES}
    ranks={}
    for k in ("auc","auc_vs_state0"):
        vals=np.asarray([row[k] for row in scores],dtype=float)
        q=np.mean(vals[boot],axis=1)
        ranks[k]=dict(author_macro=float(vals.mean()),descriptive_credit_bootstrap_95=np.quantile(q,[.025,.975]).tolist(),
                      per_credit=[float(x) for x in vals])
    return dict(**report,early_detection=detection,ranks=ranks)


def compare(sources,mode,device):
    models,training,inner={},[],{}
    ids=tuple(r["seed"] for r in sources)
    for first,second in combinations(ids,2):
        excluded=(first,second)
        fit_rows=[r for r in sources if r["seed"] not in excluded]
        model,trace=fit(fit_rows,mode,device)
        inner[excluded]={r["seed"]:infer(model,r["views"][mode],device) for r in sources if r["seed"] in excluded}
        training.append(dict(fit_sources=[r["seed"] for r in fit_rows],excluded=list(excluded),role="inner threshold",history=trace))
    scores=[]
    for row in sources:
        fit_rows=[r for r in sources if r is not row]
        calibration=calibrated([(r,inner[tuple(sorted((r["seed"],row["seed"])))][r["seed"]]) for r in fit_rows])
        require(row["seed"] not in calibration["calibration_original_ids"],"Outer camera scores leaked into its threshold")
        model,trace=fit(fit_rows,mode,device)
        scores.append(score(row,infer(model,row["views"][mode],device),calibration))
        training.append(dict(fit_sources=[r["seed"] for r in fit_rows],excluded=[row["seed"]],role="outer score",history=trace))
    final,trace=fit(sources,mode,device)
    models={k:v.cpu() for k,v in final.state_dict().items()}
    total=summarize(scores)
    print(json.dumps(dict(variant=mode,summary=total)),flush=True)
    return dict(rows=scores,summary=total,fits=training,full_data_diagnostic_train=trace),models


def run(args):
    torch.set_num_threads(2)
    started=time.monotonic()
    out=args.output
    out.mkdir()
    used=[source(Path(path),verified,seal,int(seed),args.pilot,args.expansion) for path,verified,seal,seed in args.source]
    actual=tuple(sorted(r["seed"] for r in used))
    require(len(actual)==len(set(actual)) and set(actual)<=set(EXPECTED),"Another original entered the preregistered color benchmark")
    write(out/"source-audit.json",dict(originals=[row["custody"] for row in used],number_of_independent_sources=len(used),
          matched_decisions=sum(len(r["y"]) for r in used),smoke_only=args.smoke_only))
    print(json.dumps(dict(source_proof=[r["custody"] for r in used])),flush=True)
    if args.smoke_only:
        return
    require(actual==EXPECTED,"High-fidelity fit needs three independently qualified and prospectively frozen originals")
    used.sort(key=lambda r:r["seed"])
    device=torch.device(args.device)
    model=SameCapacityTemporal()
    audit=dict(role="TRAIN replay source; exploratory, no deployment", code_sha256=sha(Path(__file__)),eligible_independent_training_sources=list(EXPECTED),
               decision_stride_native_ticks=DECISION_GRID,window_radius_native_ticks=WINDOW_RADIUS,frame_modes=VIEWS,
               sample_camera_inputs="Same native decision clocks t, exact genuine past t-1 and t-4 required in all modes.",
               exact_native_label="Original 0 to 2 contact with positive response countdown. State0-only negatives separately. Native stock or geometry never a model input.",
               same_parameter_count=sum(p.numel() for p in model.parameters()), grayscale="RGB-derived gray replicated across three channels.",
               total_known_negatives=sum(int((r["y"]==0).sum()) for r in used),all_known_contacts=sum(len(r["onsets"]) for r in used),
               false_rate_inner_gate=FALSE_LIMIT,regional_false_rate_only=True,
               caution="9 events and under 1,000 matched background negative decisions. Windows deliberately stratify events and fixed controls. False-request rates are not population estimates.",
               updates_per_fit=UPDATES,device=str(device),core_role="No new runtime action, no policy or reward change.")
    write(out/"protocol.json",audit)
    models={}
    scores={}
    for mode in VIEWS:
        scores[mode],models[mode]=compare(used,mode,device)
    weights=out/"view-diagnostic.pt"
    torch.save(models,weights)
    write(out/"report.json",dict(protocol=audit,source_audit_sha256=sha(out/"source-audit.json"),learned_frame_views=scores,
           diagnostic_weights_sha256=sha(weights),runtime_seconds=time.monotonic()-started,actor_deployments=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("pilot","expansion","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--source",nargs=4,action="append",required=True,metavar=("DIR","VERIFIED_SHA","CUSTODY_SHA","SOURCE_SEED"))
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--smoke-only",action="store_true")
    run(cli.parse_args())
