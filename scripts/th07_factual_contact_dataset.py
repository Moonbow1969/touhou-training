"""Precontact labels and frozen visual features for the registered eight TH07 originals."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.audit_th07_factorized_dwell import TEMPLATE_RECEIPT, glyph
from scripts.fit_th07_live_rgb_contact_risk import load, load_source
from scripts.fit_th07_rgb_position_probe import CameraPosition
from scripts.pack_th07_factual_contact_calibration import (
    ROSTER_SHA, TRAIN, actionable, phase, quiet_matches,
)
from scripts.score_th07_ordinary_contact_training import events
from scripts.th07_retail_fragment_intake import require, sha


PROTOCOL_SHA="d15c145ef349cd72ac12972f0671f7c3c17ef1fad1f1f5590e4ec8fa121d5070"
HORIZONS=(32,64)
HISTORY=(-24,-12,-4,0)
MIN_LEAD=9
POSITION_SCALE=np.array([384.,448.],dtype=np.float32)


def admit_representation(data, protocol, device):
    definition=protocol["representation"]
    path=data/definition["path"]
    report=load(path.parent/"report.json")
    require(sha(path)==definition["sha256"]==report["exports"]["low_rgb"]["sha256"]
            and sha(path.parent/"report.json")==definition["training_report_sha256"]
            and report["protocol"]["originals"]==definition["training_originals"]
            and set(TRAIN).isdisjoint(definition["training_originals"]), "Frozen position encoder has overlapping provenance")
    old=torch.jit.load(str(path),map_location="cpu").eval()
    core=CameraPosition()
    core.load_state_dict(old.core.state_dict(),strict=True)
    return core.requires_grad_(False).to(device).eval()


def labels(clock, active, contacts, tick):
    """Set each label only as soon as its original outcome becomes observable."""
    hit=None
    through=tick
    for future in range(tick+1,tick+HORIZONS[-1]+1):
        state=clock.get(future)
        if state is None or future not in active:
            break
        if future in contacts:
            hit=future
            through=future
            break
        abrupt_lock=state["state"]==2 and clock[future-1]["state"]!=2
        if abrupt_lock or int(state["slot_event"])&2:
            break
        through=future
    lead=None if hit is None else hit-tick
    if lead is not None and lead<MIN_LEAD:
        return None
    result=[]
    for horizon in HORIZONS:
        if lead is not None and lead<=horizon:
            result.append(1)
        else:
            result.append(0 if through>=tick+horizon else -1)
    return result,(-1 if hit is None else hit),through


@torch.inference_mode()
def visual_features(core,rgb,indices,device):
    embeddings,pose=[],[]
    for index in np.array_split(indices,max(1,int(np.ceil(len(indices)/64)))):
        images=rgb[index]
        now=images[:,3,None]
        delta=np.abs(now.astype(np.int16)-images[:,:3]).astype(np.uint8)
        current=np.broadcast_to(now,delta.shape)
        pairs=np.stack((current,delta),axis=2)
        flat=torch.from_numpy(pairs).to(device).float().div_(255).flatten(0,1).flatten(1,2)
        maps=core.encoder(flat)
        pooled=F.adaptive_avg_pool2d(maps,(4,3)).flatten(1).reshape(len(index),3,-1)
        latest=maps.reshape(len(index),3,*maps.shape[1:])[:,2]
        heat=core.context(F.adaptive_max_pool2d(latest,(28,24))).flatten(1)
        expected=heat.softmax(1)@core.centers
        embeddings.append(pooled.cpu().numpy())
        pose.append(expected.cpu().numpy())
    return np.concatenate(embeddings),np.concatenate(pose)


def audit_rows(data,item,templates):
    capture=load_source(data,item,with_images=False,include_history_custody=True)
    original=capture["history_custody"]
    relative=original["capture_reference"]
    with np.load(data/relative,allow_pickle=False) as normalized:
        observation=normalized["source_xy_valid"]
        player=normalized["source_xy"]
        state=normalized["player_state"]
    clock=original["clock"]
    active=original["native_playable_ticks"]
    all_contacts=events(clock)
    contacts={row["contact_tick"] for row in all_contacts}
    ticks=original["capture_tick"]
    clock_to_index={int(t):i for i,t in enumerate(ticks)}
    witness=glyph(original["gray"],ticks,templates)
    entry=witness["tick"] if witness else None
    admitted=[]
    excluded=Counter()
    for i,value in enumerate(ticks):
        tick=int(value)
        history=[clock_to_index.get(tick+lag) for lag in HISTORY]
        if any(j is None for j in history):
            excluded["missing_four_exact_camera_clocks"]+=1
            continue
        stamps=original["capture_ns"][history]
        if not (original["capture_playable"][history].all() and (original["stage"][history]==1).all() and (np.diff(stamps)>0).all()):
            excluded["history_camera_has_no_matched_original_clock"]+=1
            continue
        if not (observation[i] and state[i]==0 and np.isfinite(player[i]).all()
                and (player[i]>=0).all() and (player[i]<=POSITION_SCALE).all()):
            excluded["missing_exact_current_state_or_reference_pose"]+=1
            continue
        past=range(tick+HISTORY[0],tick+1)
        if any(j not in active or not actionable(clock.get(j)) for j in past):
            excluded["history_contains_unknown_or_nonactionable_native_state"]+=1
            continue
        if any(j in contacts or int(clock[j]["slot_event"])&2 for j in range(tick-16,tick+1)):
            excluded["past_16_tick_contact_or_ambiguous_contact_flag"]+=1
            continue
        validated=labels(clock,active,contacts,tick)
        if validated is None:
            excluded["contact_in_excluded_next_1_to_8_ticks"]+=1
            continue
        y,hit,observed=validated
        if y==[-1,-1]:
            excluded["right_censored_before_either_label_is_known"]+=1
            continue
        phase_now=phase(tick,entry)
        grouping=phase_now if phase(tick+HORIZONS[-1],entry)==phase_now else 4
        admitted.append((tick,i,history,y,hit,observed,grouping))
    require(bool(admitted),"No exact original risk set")
    timing=np.asarray([a[0] for a in admitted],np.int64)
    indices=np.asarray([a[2] for a in admitted],np.int32)
    targets=np.asarray([a[3] for a in admitted],np.int8)
    hit=np.asarray([a[4] for a in admitted],np.int64)
    through=np.asarray([a[5] for a in admitted],np.int64)
    groups=np.asarray([a[6] for a in admitted],np.int8)
    quiet=quiet_matches(timing,np.where(targets[:,1]<0,-2,hit),groups)
    require(np.array_equal(ticks[indices],timing[:,None]+HISTORY),"Frozen chronological RGB indices changed")
    for column,horizon in enumerate(HORIZONS):
        positives=targets[:,column]==1
        negatives=targets[:,column]==0
        require(((hit[positives]-timing[positives]>=MIN_LEAD)&(hit[positives]-timing[positives]<=horizon)).all()
                and (through[negatives]>=timing[negatives]+horizon).all(),"Native time-to-contact label support changed")
    counts=[]
    for j,horizon in enumerate(HORIZONS):
        positive=targets[:,j]==1
        late=timing>=5800
        counts.append(dict(horizon=horizon,known=int((targets[:,j]>=0).sum()),
                          positive_decisions=int(positive.sum()),contact_groups=len(np.unique(hit[positive])),
                          late_known=int(((targets[:,j]>=0)&late).sum()),late_contact_groups=len(np.unique(hit[positive&late]))))
    proof=dict(seed=item["seed"],role="train",signed_archive_sha256=item["archive_sha256"],capture_sha256=original["capture_reference_sha256"],
               capture_file=relative,native_causal_history_count=len(timing),raw_camera_count=len(ticks),
               contact_tick_witnesses=[r["contact_tick"] for r in all_contacts],letty_glyph=witness,excluded=dict(excluded),
               horizon_counts=counts,matched_quiet_links=len(quiet))
    return dict(seed=item["seed"],original_rgb=original["rgb"],ticks=timing,indices=indices,labels=targets,
                event=hit,through=through,phase=groups,quiet=quiet,
                native_pose=player[[a[1] for a in admitted]].astype(np.float32)/POSITION_SCALE,proof=proof)


def prepare(data, protocol, device, output):
    registry=data/"th07-live-rgb-risk-full-roster.json"
    require(sha(registry)==protocol["source_roster_sha256"]==ROSTER_SHA,"The original input registration changed")
    items=[item for item in load(registry)["cases"] if item["risk_role"]=="train"]
    require(tuple(item["seed"] for item in items)==TRAIN==tuple(protocol["training_credit_ids"])
            and len({item["archive_sha256"] for item in items})==len(TRAIN),"Original role or independence differs")
    references=data/"th07-normal-letty-entry-audit"
    receipt=references/"camera-template-calibration.json"
    file=references/"original-letty-camera-template.npz"
    require(sha(receipt)==TEMPLATE_RECEIPT and sha(file)==load(receipt)["template_sha256"],"Known Letty phase fixture changed")
    with np.load(file,allow_pickle=False) as stored:
        templates=tuple(stored[name].copy() for name in ("name","tail"))
    encoder=admit_representation(data,protocol,device)
    result=[]
    for item in items:
        row=audit_rows(data,item,templates)
        row["appearance"],row["pixel_pose"]=visual_features(encoder,row.pop("original_rgb"),row["indices"],device)
        identity=output/f"{row['seed']}-indices.npz"
        np.savez_compressed(identity,**{key:row[key] for key in ("ticks","indices","labels","event","through","phase","quiet")})
        row["proof"].update(indices_file=identity.name,indices_sha256=sha(identity))
        result.append(row)
    return result
