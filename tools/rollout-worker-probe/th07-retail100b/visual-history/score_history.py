"""Independently reproduce chronological visual-history inference from the physical camera packets."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np
import torch

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def fields(path):
    return np.atleast_1d(np.genfromtxt(path,delimiter=",",names=True,dtype=None,encoding=None))

def score(case, protocol, actor_file, parent_file):
    tr=read(case/"source-transfer.json")
    assert tr["protocol_sha256"]==sha(protocol)
    for n,h in tr["member_sha256"].items():assert sha(case/n)==h,n
    roster=read(protocol);row,=[r for r in roster["lanes"] if (r["seed"],r["arm"])==(tr["seed"],tr["arm"])]
    assert row["role"]=="train" and row["sha256"]==sha(actor_file)
    assert sha(parent_file)=="a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e"
    result=read(case/"disposition.json")
    if not (case/"verified.json").is_file():
        return dict(seed=row["seed"],arm=row["arm"],host=row["host"],known_endpoint=False,technical_status=result["status"],source_transfer_sha256=sha(case/"source-transfer.json"))
    verified=read(case/"verified.json")
    assert result["verified_sha256"]==sha(case/"verified.json")
    with np.load(case/"policy-trace.npz",allow_pickle=False) as npz:
        frames,t,ns,a,logp,v,indices,pre,tokens=[npz[n] for n in ("frames","native_tick","camera_ns","action","logp","value","history_input_rows","difference_input_row","returned_visual_tokens")]
    ctl=fields(case/"controls.csv");ap=fields(case/"applied.csv");native=fields(case/"native-input.csv")
    assert frames.dtype==np.uint8 and tokens.shape==(len(t),128) and np.array_equal(t,ctl["tick"]) and np.array_equal(t,ap["camera_tick"])
    stage=native["stage"][np.searchsorted(native["ns"],ns,side="right")-1]
    assert np.all(native["rank"]==1) and np.all(native["shot"]==0) and np.all(native["continues"]==0) and (native["lives"][0],native["bombs"][0])==(2,3)
    assert np.array_equal(np.r_[False,np.diff(t)<=0],np.r_[False,np.diff(stage)!=0]),"Stage and local packet clock reset disagree"
    previous=np.full(len(t),-1,dtype=np.int32)
    past=np.full((len(t),3),-1,dtype=np.int32)
    for st in np.unique(stage):
        mapping={int(t[i]):int(i) for i in np.flatnonzero(stage==st)}
        for tick,i in mapping.items():
            previous[i]=mapping.get(tick-4,-1)
            past[i]=[mapping.get(tick-lag,-1) for lag in [4,12,24]]
    assert np.array_equal(past,indices) and np.array_equal(previous,pre)
    assert (past<np.arange(len(t))[:,None]).all()
    delta=np.zeros_like(frames);available=previous>=0
    delta[available]=np.abs(frames[available].astype(np.int16)-frames[previous[available]].astype(np.int16)).astype(np.uint8)
    images=torch.from_numpy(np.stack([frames,delta],1)).float()/255.
    torch.set_num_threads(1)
    model=torch.jit.load(str(actor_file),map_location="cpu").eval();legacy=torch.jit.load(str(parent_file),map_location="cpu").eval()
    features=[];measured=[];observed=[];all_heads=True
    with torch.inference_mode():
        for ab in torch.arange(len(t)).split(48):
            m=len(ab);out=model(images[ab],torch.zeros(m,3,128),torch.zeros(m,3,dtype=torch.bool))
            features.append(out[5])
        features=torch.cat(features)
        for ab in torch.arange(len(t)).split(48):
            j=torch.as_tensor(past[ab.numpy()]).long();present=j>=0
            prior=features[j.clamp_min(0)]*present[:,:,None]
            heads=model(images[ab],prior,present)
            baseline=legacy(images[ab])
            all_heads=all_heads and all(torch.equal(heads[k],baseline[k]) for k in [2,3,4])
            actions=torch.from_numpy(a[ab.numpy()]).long()
            measured.append(torch.stack([head.log_softmax(-1).gather(1,actions[:,k,None])[:,0] for k,head in enumerate(heads[:4])],1))
            observed.append(heads[4][:,0])
    lp_error=float(np.max(np.abs(torch.cat(measured).numpy()-logp)));v_error=float(np.max(np.abs(torch.cat(observed).numpy()-v)))
    feature_error=float(np.max(np.abs(features.numpy()-tokens)))
    assert lp_error<=8e-4 and v_error<=3e-4 and feature_error<=1e-4 and all_heads,(lp_error,v_error,feature_error,all_heads)
    masks=np.array([16,0,32])[a[:,0]//3]|np.array([64,0,128])[a[:,0]%3]|4*a[:,1]|a[:,2]|2*a[:,3]
    assert np.array_equal(masks,ap["requested_word"]) and np.array_equal(masks,ctl["requested"])
    inspected=matched=full=exact=0
    offset=int(verified["record_offset"])
    for st in set(stage.tolist()):
        raw=np.frombuffer((case/f"record-stage{int(st)}.bin").read_bytes(),dtype="<u2",offset=44).reshape(-1,2)[:,0]
        cap=int(native["tick"][native["stage"]==st].max())
        for i in np.flatnonzero(stage==st):
            slots=np.arange(int(t[i])+1,min(int(t[i])+4,cap)+1)
            if len(slots)==0:continue
            assert max(slots+offset)<len(raw) and min(slots+offset)>=0
            words=raw[slots+offset]&247
            inspected+=1;matched+=bool(np.any(words==masks[i]))
            if len(slots)==4:
                full+=1;exact+=bool(np.all(words==masks[i]) and (i+1==len(t) or stage[i+1]!=st or t[i+1]-t[i]==4))
    assert full==verified["complete_windows"] and exact==verified["strict_exact"]
    # Score the requested outcomes even when a technical input interval fails.
    return dict(seed=row["seed"],arm=row["arm"],host=row["host"],role=row["role"],source_transfer_sha256=sha(case/"source-transfer.json"),policy_sha256=row["sha256"],known_endpoint=True,outcome=verified["outcome"],original_strict=verified["passed"],stage2=verified["stage2"],stage2_resources=verified["stage2_resources"],stage1_native_ticks=verified["stage1_native_ticks"],stage1_deaths=verified["stage1_deaths"],first_stage1_death=next((r for r in verified["deaths"] if r["stage"]==1),None),actual_bombs=verified["actual_bombs"],terminal_stock=verified["terminal_stock"],zero_continue=verified["terminal_continues"]==0,original_score=verified["original_saved_score"],decisions=len(t),exact_four_windows=exact,full_windows=full,native_masks_with_observed_original_consumption=matched,windows_starting_before_terminal=inspected,record_offset=offset,max_abs_logp_error=lp_error,max_abs_critic_error=v_error,max_abs_visual_embedding_error=feature_error,unchanged_heads_bitwise_at_matched_batch=all_heads,exact_history_row_proofs=int(past.size),all_three_prior_tokens_available=int(np.all(past>=0,axis=1).sum()),missing_delta_pairs=int((pre<0).sum()),focus_fraction=float(a[:,1].mean()),shoot_fraction=float(a[:,2].mean()),bomb_request_fraction=float(a[:,3].mean()),movement_switch_fraction=float(np.mean(a[1:,0]!=a[:-1,0])),native_ticks_per_second=verified["stage1_native_ticks_per_wall_second"])
if __name__=="__main__":
    parse=argparse.ArgumentParser()
    for key in ("case","protocol","actor_file","parent_file","out"):parse.add_argument(key,type=Path)
    args=vars(parse.parse_args());out=args.pop("out");result=score(**args)
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result))

