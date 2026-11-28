"""Held-original controls and conditional tests for verified two-stream TH07 outcomes."""

import numpy as np
import torch

from scripts.th07_relative_move_advantage import DIRECTIONS, RelativeMoveAdvantage, movement_logits


PERMUTATIONS=1000
NULL_SEED=21773002
NATIVE_CLOCKS=(2200,3200)
COMPARATORS=("phase_prior","clock_prior","clock_pose_prior")


def origin_weights(credits):
    _,identity,count=np.unique(credits,return_inverse=True,return_counts=True)
    return 1/(len(count)*count[identity])


def weighted_directions(centered,credits,weights,indices):
    mass=origin_weights(credits[indices])*weights[indices]
    return np.average(centered[indices],axis=0,weights=mass)


def frozen_horizontal_pose(block,initializer,device):
    if initializer is None:
        return None
    model=RelativeMoveAdvantage().to(device).eval()
    for name,state in initializer.items():
        getattr(model,name).load_state_dict(state,strict=True)
    with torch.inference_mode():
        raw=model.visual(block["rgb"].to(device).float()/255)
        predicted=model.pose(raw).flatten(1).softmax(1)@model.locations
    return (predicted[:,0]*model.native_scale[0]).cpu().numpy()


def weighted_terciles(values,creds):
    idx=np.argsort(values,kind="stable")
    mass=origin_weights(creds)[idx]
    return np.interp([1/3,2/3],mass.cumsum()-.5*mass,values[idx])


def clock_priors(block,train,test,predicted_x):
    clocks=block["tick"]
    credits=block["credit"]
    weights=block["direction_weight"]
    mean=block["outcomes"].mean(2)/160
    centered=mean-mean.mean(1,keepdims=True)
    values={"clock_prior":[]}
    evidence={"clock_prior":[]}
    global_bins=None
    if predicted_x is not None:
        values["clock_pose_prior"]=[]
        evidence["clock_pose_prior"]=[]
        global_bins=weighted_terciles(predicted_x[train],credits[train])
    for index in test:
        match=train[clocks[train]==clocks[index]]
        same=match if len(match) else train
        values["clock_prior"].append(weighted_directions(centered,credits,weights,same))
        evidence["clock_prior"].append(dict(tick=int(clocks[index]),mode="exact clock" if len(match) else "pooled other clocks",
                                            train_credits=np.unique(credits[same]).tolist()))
        if predicted_x is None:
            continue
        enough=len(np.unique(credits[match]))>=3
        bins=weighted_terciles(predicted_x[match],credits[match]) if enough else global_bins
        bucket=int(np.searchsorted(bins,predicted_x[index],side="right"))
        matched_bin=match[np.searchsorted(bins,predicted_x[match],side="right")==bucket]
        subset=matched_bin if len(matched_bin) else same
        values["clock_pose_prior"].append(weighted_directions(centered,credits,weights,subset))
        evidence["clock_pose_prior"].append(dict(tick=int(clocks[index]),predicted_x=float(predicted_x[index]),tercile_boundaries=bins.tolist(),
                                                 held_tercile=bucket,cutpoint_training_scope="exact clock" if enough else "pooled train",
                                                 mode="exact clock and image pose tercile" if len(matched_bin) else ("exact clock" if len(match) else "pooled other clocks"),
                                                 train_credits=np.unique(credits[subset]).tolist()))
    return {key:np.stack(rows) for key,rows in values.items()},evidence


def ranks(v):
    order=np.argsort(v,kind="stable")
    _,begin,counts=np.unique(v[order],return_index=True,return_counts=True)
    result=np.empty(len(v),np.float64)
    result[order]=np.repeat(begin+(counts-1)/2,counts)
    return result


def rank_pair(p,t,subset):
    p,t=p[subset],t[subset]
    i,j=np.triu_indices(len(p),1)
    predicted=p[i]-p[j]
    true=t[i]-t[j]
    known=true!=0
    if not known.any():
        return dict(untied_pairs=0,concordance=None,spearman=None)
    a,b=ranks(p), ranks(t)
    a-=a.mean()
    b-=b.mean()
    denominator=np.linalg.norm(a)*np.linalg.norm(b)
    return dict(untied_pairs=int(known.sum()),concordance=float(((predicted[known]*true[known]>0)+.5*(predicted[known]==0)).mean()),
                spearman=float(a@b/denominator) if denominator else None)


def per_anchor_rank(estimate,ticks,strong):
    result=[]
    for p,t,s in zip(estimate,ticks,strong,strict=True):
        total=t.mean(1)
        all_directions=np.ones(DIRECTIONS,dtype=bool)
        report=lambda mask:dict(stream0=rank_pair(p,t[:,0],mask),stream1=rank_pair(p,t[:,1],mask),two_stream_mean=rank_pair(p,total,mask))
        result.append(dict(all_observed=report(all_directions),strong_only=report(s)))
    return result


def potentials(outcomes,free,free_valid,limit):
    clipped=np.minimum(outcomes,limit)
    oracle=clipped.mean(2).argmax(1)
    selected=clipped[np.arange(len(clipped)),oracle,:]
    measured=np.minimum(free,limit)
    return dict(oracle_move=oracle.tolist(),oracle_mean_ticks=float(selected.mean()),
                free_matched_rng_cells=int(free_valid.sum()),free_matched_mean_ticks=float(measured[free_valid].mean()) if free_valid.any() else None,
                oracle_minus_free_ticks=float((selected[free_valid]-measured[free_valid]).mean()) if free_valid.any() else None)


def null_summary(seen,draws):
    point=float(seen)
    hi=float(np.quantile(draws,.95))
    return dict(actual=point,permutations=len(draws),null_mean=float(draws.mean()),one_sided_95=hi,
                exceeds_one_sided_95=point>hi,one_sided_probability=float((1+np.sum(draws>=point))/(1+len(draws))))


def permutation_checks(parent,estimates,outcomes,strong,credits):
    images={"visual_relative":estimates["visual_relative"]}
    alternatives={key:estimates[key] for key in COMPARATORS if key in estimates}
    pred={**images,**alternatives}
    base=torch.from_numpy(parent).double()
    p=base.softmax(1).numpy()
    delta={key:movement_logits(base,torch.from_numpy(scores).double()).softmax(1).numpy()-p for key,scores in pred.items()}
    mass=origin_weights(credits)
    rng=np.random.default_rng(NULL_SEED)
    permutation=rng.random((PERMUTATIONS,len(credits),DIRECTIONS)).argsort(2)
    anchors=np.arange(len(credits))[None,:,None]
    permuted=outcomes[anchors,permutation]
    values={}
    for horizon in (64,160):
        real=np.minimum(outcomes,horizon).mean(2)
        null=np.minimum(permuted,horizon).mean(3)
        actual={key:float(np.einsum("a,ad,ad->",mass,d,real)) for key,d in delta.items()}
        draws={key:np.einsum("a,ad,pad->p",mass,d,null) for key,d in delta.items()}
        v="visual_relative"
        values[str(horizon)]={f"{v}_versus_same_intervention_parent":null_summary(actual[v],draws[v])}
        for name in alternatives:
            values[str(horizon)][f"{v}_versus_{name}"]=null_summary(actual[v]-actual[name],draws[v]-draws[name])
    # Ranking comparisons permute the two paired streams and quality flags together.
    a,b=np.triu_indices(DIRECTIONS,1)
    truth=outcomes.mean(2)
    true_delta=truth[:,a]-truth[:,b]
    measured=np.concatenate((truth[None],permuted.mean(3)),axis=0)
    allowed=np.concatenate((strong[None],strong[anchors,permutation]),axis=0)
    directions=measured[:,:,a]-measured[:,:,b]
    valid=(directions!=0)&allowed[:,:,a]&allowed[:,:,b]
    fold_units=[np.flatnonzero(credits==i) for i in np.unique(credits)]
    available=[unit for unit in fold_units if (valid[0,unit]).any()]
    rank={}
    for name,estimates_by_anchor in pred.items():
        sign=np.sign(estimates_by_anchor[:,a]-estimates_by_anchor[:,b])
        scores=(sign[None]*directions>0)+.5*(sign[None]==0)
        fold=[]
        for unit in available:
            denominator=valid[:,unit].sum((1,2))
            fold.append((scores[:,unit]*valid[:,unit]).sum((1,2))/denominator)
        if fold:
            rank[name]=np.stack(fold).mean(0)
    result={}
    for name in alternatives:
        if name in rank:
            delta_rank=rank["visual_relative"]-rank[name]
            result[f"visual_relative_versus_{name}"]=null_summary(delta_rank[0],delta_rank[1:])
    return dict(direction_permutation_seed=NULL_SEED,shared_permutation_both_rng_streams=True,macro_unit="whole original credit",
                value=values,strong_rank=result,strong_rank_eligible_credits=len(available),measured_pairwise_anchor_deltas=int((true_delta!=0).sum()))
