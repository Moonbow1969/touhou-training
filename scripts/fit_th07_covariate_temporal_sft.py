"""Source-held likelihood-ratio weighting of original TH07 human Movement/Focus imitation."""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts import fit_th07_visual_history_sft as legacy
from scripts.th07_retail_fragment_intake import FRAME, HEADS, PARENT, require, sha

SOURCES = (21771251,21771252,21771253,21771254,21771351,21771352,21771353,21771354)
LIVE_REG = "fb6691ecb2e6619a3661df8ac04d5131836c722a8c9aeac5ad37dd0e13972c25"
HUMAN_REG = "6f18a58d63b4943ea08653c2fabe9e0c3cce90c02c67e6da56f632a6a9679454"
AGENT_REPLAY_REG = "32c23209805f1b8e88f88fe18b16cb9c95398316d08a5053290c4c0d27617488"

def dump(path, obj):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)

def live_intake(root, seed, net, device):
    path = root / "raw" / f"{seed}-parent"
    check = legacy.load(path / "verified.json")
    require(check["seed"] == seed and check["native_rank"] == 1 and check["role"] == "train"
            and check["sha256"] == PARENT and not check["stage2"], "Unexpected live game source")
    if not check["passed"]:
        return None
    manifest = legacy.load(path / "source-transfer.json")
    source = path / "policy-trace.npz"
    require(manifest["protocol_sha256"] == LIVE_REG and sha(source) == manifest["member_sha256"][source.name],
            "Live gray source digest mismatch")
    with np.load(source, allow_pickle=False) as z:
        t, pixels = z["native_tick"], z["frames"]
    row = camera_features(t, pixels, net, device)
    return dict(row, author=str(seed), source_audit_sha256=sha(path/"verified.json"), camera_sha256=sha(source))


def replay_intake(root, source, net, device):
    pixels, clock, decisions, _ = legacy.verified_reader(root, source, AGENT_REPLAY_REG)
    suffix = {lag for history in legacy.HISTORY.values() for lag in history}
    required = suffix | {lag + 4 for lag in suffix}
    row = camera_features(clock, pixels, net, device, decisions=decisions, required=required)
    return dict(row, author=str(source["source_id"]), source_audit_sha256=source["source_audit_sha256"],
                camera_sha256=source["low_sha256"])


def camera_features(t, pixels, net, device, *, decisions=None, required=None):
    require(pixels.shape == (len(t),*FRAME) and pixels.dtype == np.uint8 and (np.diff(t)>0).all(),
            "Original live frame indexing changed")
    clock = {int(f): i for i,f in enumerate(t)}
    if decisions is None:
        decisions = t
    if required is None:
        required = {0,4,8,12,16,24,28}
    good = np.array([all(int(f)-k in clock for k in required) for f in decisions])
    selected = decisions[good]
    require(len(selected)>0, "No verified exact age histories in the original optical source")
    indices = np.array([[clock[int(f)-k] for k in legacy.HISTORY["wide"]] for f in selected])
    unique = np.unique(indices)
    prior = [clock[int(t[i])-4] for i in unique]
    features = []
    with torch.inference_mode():
        for i in range(0,len(unique),96):
            q,p = unique[i:i+96], prior[i:i+96]
            diff = np.abs(pixels[q].astype(np.int16)-pixels[p]).astype(np.uint8)
            image = torch.from_numpy(np.stack((pixels[q],diff),1)).to(device).float()/255
            features.append(legacy.hidden(net,image).cpu())
    wide = torch.cat(features)[np.searchsorted(unique,indices)]
    return dict(t=selected, by_arm={"wide":wide}, omitted=int((~good).sum()))

def domain_x(row, device):
    x = row["by_arm"]["wide"].to(device)
    return torch.cat((x[:,0],*(x[:,0]-x[:,j] for j in range(1,4))),1)

def discriminant(human, live):
    # Balanced class prior; training rows are uniform within each domain.
    a,b = torch.cat(human),torch.cat(live)
    mu = (a.mean(0)+b.mean(0))/2
    scale = (((a-mu).square().mean(0)+(b-mu).square().mean(0))/2).sqrt().clamp_min(.03)
    a,b = (a-mu)/scale,(b-mu)/scale
    w = torch.zeros(a.shape[1],device=a.device,requires_grad=True)
    bias = torch.zeros((),device=a.device,requires_grad=True)
    opt = torch.optim.LBFGS([w,bias], max_iter=32, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        obj = .5*(F.softplus(a@w+bias).mean()+F.softplus(-(b@w+bias)).mean())+.025*w.square().sum()
        obj.backward()
        return obj
    opt.step(closure)
    return lambda v: (((v-mu)/scale)@w.detach()+bias.detach()).detach().cpu().numpy().astype(np.float64)

def auc(h,l):
    hs = np.sort(h)
    return float(((np.searchsorted(hs,l,"left")+np.searchsorted(hs,l,"right"))*.5).mean()/len(h))

def classifier_metrics(h,l):
    return {"human_n":len(h),"live_n":len(l),"auc":auc(h,l),"balanced_nll":
            float((np.logaddexp(0,h).mean()+np.logaddexp(0,-l).mean())*.5)}

def paired_render_controls(root, replays, net, device):
    """Compare capture modes on the same policy trajectories and native clocks."""
    paired = []
    for replay in replays:
        original = live_intake(root, int(replay["author"]), net, device)
        t, original_rows, replay_rows = np.intersect1d(original["t"], replay["t"], assume_unique=True, return_indices=True)
        require(len(t)>0, "Original trajectory replay has no common exact camera history")
        paired.append({"t": t, "live": domain_x(original, device)[original_rows],
                       "replay": domain_x(replay, device)[replay_rows]})
    return paired


def trained(rows, arm, weights, device):
    torch.manual_seed(legacy.SEED)
    rng = torch.Generator().manual_seed(legacy.SEED)
    model = legacy.HistoryResidual(move_focus=True).to(device)
    x,base,label = legacy.dataset(rows,arm,device)
    w = torch.tensor(weights,device=device,dtype=torch.float32)
    w = w/w.mean()
    opt = torch.optim.AdamW(model.parameters(),lr=.0007)
    curve = []
    for i in range(legacy.UPDATES):
        j = torch.randint(len(x),(legacy.BATCH,),generator=rng).to(device)
        h = (base[j]+model(x[j])).split(HEADS,1)
        loss = (w[j]*(F.cross_entropy(h[0],label[j,0],reduction="none")+
                      F.cross_entropy(h[1],label[j,1],reduction="none"))).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i%50==0 or i+1==legacy.UPDATES:
            curve.append([i+1,float(loss.detach())])
    return model.eval(),curve

def nll(row,model,arm,device,scopes):
    x,b,y = legacy.dataset([row],arm,device)
    with torch.inference_mode():
        parts = []
        for i in range(0,len(x),256):
            stop = i+256
            h = (b[i:stop]+model(x[i:stop])).split(HEADS,1)
            parts.append(torch.stack([F.cross_entropy(h[k],y[i:stop,k],reduction="none") for k in (0,1)],1).cpu().numpy())
        loss = np.concatenate(parts)
    return {name:dict(n=int(mask.sum()),movement=float(loss[mask,0].mean()),focus=float(loss[mask,1].mean()),
                      joint=float(loss[mask].sum(1).mean())) for name,mask in scopes.items() if mask.any()}

def main(d,out,device,agent_replay=None):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    H,L = d/"th07-dual-resolution-human-train", d/"th07-two-host-rgb96-train"
    base = d/"chained-six-game-ppo/policy/policy.ts"
    roster = legacy.load(H/"qualified-train.json")
    require(sha(H/"protocol.json")==HUMAN_REG==roster["protocol_sha256"] and sha(L/"protocol.json")==LIVE_REG
            and sha(base)==PARENT and len(set(r["author"] for r in roster["rows"]))==8, "Registered source mismatch")
    replays = None
    if agent_replay:
        require(sha(agent_replay/"protocol.json") == AGENT_REPLAY_REG, "Original same-render replay roster changed")
        replays = legacy.load(agent_replay/"qualified-train.json")
        require(replays["role"] == "train" and replays["protocol_sha256"] == AGENT_REPLAY_REG,
                "Wrong completed original agent replay intake")
        enrolled = [row["source_id"] for row in replays["rows"]]
        require(len(enrolled) >= 4 and len(set(enrolled)) == len(enrolled) and set(enrolled) <= set(SOURCES) - {21771254},
                "Agent domain observations are incomplete or contain a technically excluded live source")
    out.mkdir(parents=True,exist_ok=True)
    plan = dict(study="TH07 retail 1.00b Normal Stage 1, source-held gray-only density ratios for imitation",
        domain_prior=[.5,.5],human_registry=HUMAN_REG,live_registry=LIVE_REG,human_list_sha256=sha(H/"qualified-train.json"),
        parent_sha256=PARENT,source_code_sha256=sha(Path(__file__)),legacy_sha256=sha(Path(legacy.__file__)),
        human_order=[r["author"] for r in roster["rows"]],live_all=SOURCES,native_excluded=21771254,
        domain="512 frozen gray coordinates: u0, u0-u4, u0-u12, u0-u24; RGB, tick, host, actions, stocks excluded",
        domain_fit="equal row-weighted domain priors; train-only standardization floor .03; logistic .025*sum(w^2), LBFGS32",
        crossfit="8 outer folds hold human i and sorted eligible live i%7; each training human's weights separately omit that author AND outer held human and held live; all classifier training exclusively uses other sources",
        weight="clip exp(agent logit) [.1,10] then normalize by outer training mean",
        criterion="primary wide, held-author highest unrounded-logit quartile, ceil(n/4), stable tie within source. Require >=3% reduction in joint movement+focus NLL on >=6/8 authors and minimum outer-training ESS/N>=.20.",
        controls="current and wide; uniform and weighted identical RNG, init, optimizer. Report all, late native tick >=4000, shared early32..3999 and quartile intersections. Clock conditional domains equally weighted 256-tick bins in shared early interval.",
        updates=legacy.UPDATES,batch=legacy.BATCH,seed=legacy.SEED,learning_rate=.0007,
        timing="Each raw current and each explicit lag uses exact camera at t and t-4. Human replay blocking vs policy original freeze may differ in presented render age. Native t is measurable; no shared identified presentation ordinal.")
    if replays:
        plan.update(agent_replay_registry=AGENT_REPLAY_REG, qualified_replay_list_sha256=sha(agent_replay/"qualified-train.json"),
                    paired_render_control="Retrain both classifiers on identical original agent seeds and intersected exact "
                                          "native camera clocks. Hold the same complete agent source and human author out.",
                    timing="Both domains are rendered by the original frozen human replay camera protocol. "
                           "The same exact causal image age gate is used on each source's physically qualified decision rows. "
                           "Matched renderer acquisition reduces a control difference, and presentation timing remains a measured limitation.")
    protocol = out/"protocol.json"
    if protocol.exists():
        require(legacy.load(protocol)==json.loads(json.dumps(plan)),"Refusing to overwrite a different registration")
    else:
        dump(protocol,plan)
    print("START",os.getpid(),sha(protocol),flush=True)
    parent = torch.jit.load(str(base),map_location=device).eval()
    human = []
    for row in roster["rows"]:
        human.append(legacy.intake(H,row,HUMAN_REG,parent,device))
        print("HUMAN",row["author"],len(human[-1]["t"]),flush=True)
    if replays:
        live = [replay_intake(agent_replay, row, parent, device) for row in sorted(replays["rows"], key=lambda r: r["source_id"])]
    else:
        live = [r for seed in SOURCES if (r:=live_intake(L,seed,parent,device)) is not None]
        require([int(r["author"]) for r in live]==[s for s in SOURCES if s!=21771254],"Unexpected actual native admissions")
    print("LIVE",[(r["author"],len(r["t"])) for r in live],flush=True)
    h,l = [domain_x(r,device) for r in human],[domain_x(r,device) for r in live]
    paired = paired_render_controls(L, live, parent, device) if replays else None
    folds = []
    residuals = {}
    for i,row in enumerate(human):
        j=i%len(live)
        rest=[k for k in range(len(human)) if k!=i]
        train_h=[human[k] for k in rest]
        train_l=[x for k,x in enumerate(l) if k!=j]
        cls=discriminant([h[k] for k in rest],train_l)
        hs,ls=cls(h[i]),cls(l[j])
        eligible=np.ones(len(hs),bool)
        quartile=np.zeros(len(hs),bool)
        quartile[np.argsort(-hs,kind="stable")[:(len(hs)+3)//4]]=True
        t,v=row["t"],live[j]["t"]
        late=t>=4000
        early=(t>=32)&(t<4000)
        masks=dict(all=eligible,most_agent_quartile=quartile,late=late,common_clock_early=early,
                   late_most_agent=late&quartile,early_most_agent=early&quartile)
        matches=[]
        for lo in range(32,4000,256):
            hi=min(lo+256,4000)
            a,b=hs[(t>=lo)&(t<hi)],ls[(v>=lo)&(v<hi)]
            if len(a) and len(b):
                matches.append(dict(native_tick_lo=lo,native_tick_hi_exclusive=hi,**classifier_metrics(a,b)))
        w=np.concatenate([np.exp(np.clip(discriminant([h[n] for n in rest if n!=k], train_l)(h[k]),
                                         np.log(.1),np.log(10))) for k in rest])
        wm=dict(rows=len(w),ess=float(w.sum()**2/np.square(w).sum()),ess_fraction=float(w.mean()**2/np.square(w).mean()),
                clip_low_fraction=float((w<=.100001).mean()),clip_high_fraction=float((w>=9.9999).mean()),
                quantiles=np.quantile(w,[0,.25,.5,.75,.95,1]).tolist())
        fold=dict(author=row["author"],held_live=live[j]["author"],domain_test=classifier_metrics(hs,ls),
                  matched_clock_auc=float(np.mean([m["auc"] for m in matches])),clock_bin_metrics=matches,weight=wm,arms={})
        if paired:
            control = {}
            for mode in ("live", "replay"):
                by_mode = [r[mode] for n,r in enumerate(paired) if n!=j]
                render_fit = discriminant([h[n] for n in rest], by_mode)
                control[mode] = classifier_metrics(render_fit(h[i]), render_fit(paired[j][mode]))
            fold["same_agent_trajectory_render_control"] = control
        scores_file=out/f"fold-{i+1}-visual-weights.npz"
        np.savez_compressed(scores_file,train_source_offsets=np.cumsum([0]+[len(k["t"]) for k in train_h]),
                       train_authors=np.array([k["author"] for k in train_h]),train_weights=w,
                       held_human_tick=t,held_live_tick=v,held_human_agent_logit=hs,held_live_agent_logit=ls,
                       held_human_top_quartile=quartile)
        for arm in ("current","wide"):
            for weighting in ("uniform","weighted"):
                model,curve=trained(train_h,arm,w if weighting=="weighted" else np.ones_like(w),device)
                fold["arms"][arm+"_"+weighting]=dict(scores=nll(row,model,arm,device,masks),curve=curve)
                residuals[(row["author"],arm,weighting)] = {name: value.cpu() for name,value in model.state_dict().items()}
        folds.append(fold)
        dump(out/f"fold-{i+1}.json",fold)
        print("FOLD",i+1,row["author"],"ESS",wm["ess_fraction"],"AUC",fold["domain_test"]["auc"],
              "quartile",[fold["arms"]["wide_"+k]["scores"]["most_agent_quartile"]["joint"] for k in ("uniform","weighted")],flush=True)
    scopes=sorted({s for f in folds for s in f["arms"]["wide_uniform"]["scores"]})
    macro={}
    for scope in scopes:
        macro[scope]={}
        for arm in folds[0]["arms"]:
            scores=[f["arms"][arm]["scores"][scope] for f in folds if scope in f["arms"][arm]["scores"]]
            macro[scope][arm]={k:float(np.mean([r[k] for r in scores])) for k in ("movement","focus","joint")}
            macro[scope][arm]["authors"]=len(scores)
    improvement=[]
    for f in folds:
        u,v=[f["arms"]["wide_"+k]["scores"]["most_agent_quartile"]["joint"] for k in ("uniform","weighted")]
        improvement.append(1-v/u)
    count=sum(bool(x>=.03) for x in improvement)
    ess=min(f["weight"]["ess_fraction"] for f in folds)
    checkpoint = out/"source-held-residual-heads.pt"
    temporary_checkpoint = checkpoint.with_suffix(".pt.part")
    torch.save(residuals, temporary_checkpoint)
    temporary_checkpoint.replace(checkpoint)
    report=dict(protocol_sha256=sha(protocol),role="offline cross-source prediction diagnostic",fold_count=len(folds),
                independent_live_sources=len(live),agent_camera_mode="original replay" if replays else "live",
                held_agent_sources_by_fold=[r["held_live"] for r in folds],macro_author_nll=macro,
                primary_relative_improvement_per_author=improvement,authors_above_three_percent=count,
                min_training_ess_fraction=ess,meets_diagnostic_gate=bool(count>=6 and ess>=.2),
                domain_auc_mean=float(np.mean([f["domain_test"]["auc"] for f in folds])),
                common_clock_auc_mean=float(np.mean([f["matched_clock_auc"] for f in folds])),
                timing_limitation=plan["timing"],human_sources=[dict(author=r["author"],n=len(r["t"]),omitted=r["omitted"],source_audit_sha256=r["source_audit_sha256"]) for r in human],
                live_sources=[dict(seed=r["author"],n=len(r["t"]),omitted=r["omitted"],source_audit_sha256=r["source_audit_sha256"],gray_sha256=r["camera_sha256"]) for r in live],
                residual_checkpoint_sha256=sha(checkpoint),
                folds_sha256=[sha(out/f"fold-{i+1}.json") for i in range(len(folds))],
                device=device,torch_version=torch.__version__,elapsed_seconds=time.monotonic()-start)
    if paired:
        report["same_agent_trajectory_render_control"] = {
            "independent_sources": len(paired), "shared_native_camera_rows": sum(len(r["t"]) for r in paired),
            "held_source_macro_auc": {
                mode: float(np.mean([f["same_agent_trajectory_render_control"][mode]["auc"] for f in folds]))
                for mode in ("live", "replay")}}
    dump(out/"report.json",report)
    print("DONE",json.dumps({k:report[k] for k in ("authors_above_three_percent","min_training_ess_fraction","meets_diagnostic_gate","elapsed_seconds")}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    p.add_argument("--agent-replay",type=Path)
    args=p.parse_args()
    main(args.data.resolve(),args.output.resolve(),args.device,args.agent_replay)
