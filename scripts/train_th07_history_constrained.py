"""Train a TH07 movement head from exact differentiable rollout moments on human TRAIN clips."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.train_th07_asymmetric_dwell import (
    ARCHIVED_SCALAR, DWELL_AUDIT, FEATURE_CACHE, HORIZON, MAX_AGE, NEUTRAL, PARENT, SEED,
    export, fit, load_groups, scalar_forward, shadow_parent, teacher_metrics,
)
from scripts.fit_th07_focus_only import write
from scripts.th07_retail_fragment_intake import require, sha


CLIP = 48
WARMUP = 8
UPDATES = 120
RATE_TOLERANCE = .03
TAIL_RATE = .10
CDF_TOLERANCE = .10
TEACHER_TOLERANCE = .02
MOVING_CDF = (1, 2, 3, 4, 6, 8, 12, 16, 24)
PHASES = ("whole_stage1", "before_tick2000", "first_384_from_confirmed_letty")
K = 5 + 2*len(MOVING_CDF)


def clips(row):
    ticks = row["ticks"]
    continuous = (np.diff(ticks) == HORIZON) & (row["previous"][1:] == row["chosen"][:-1]).numpy()
    starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(continuous, CLIP-1).all(1))
    ends = ticks[starts+CLIP-1]
    letty = row["letty"]
    return dict(whole_stage1=starts, before_tick2000=starts[(ticks[starts]>=16)&(ends<2000)],
                first_384_from_confirmed_letty=starts[(ticks[starts]>=letty)&(ends<letty+384)] if letty is not None else starts[:0])


def expert_neutral_tail(groups):
    completed = []
    for row in groups:
        ticks, y = row["ticks"], row["chosen"].numpy()
        boundaries = np.r_[0, np.flatnonzero((np.diff(ticks)!=HORIZON)|(np.diff(y)!=0))+1, len(y)]
        begins, ends = boundaries[1:-1], boundaries[2:]
        valid = (ends<len(y))&(y[begins]==NEUTRAL)&(ticks[begins]-ticks[begins-1]==HORIZON)
        begin, end = begins[valid], ends[valid]
        complete = ticks[end]-ticks[end-1]==HORIZON
        completed.extend((end-begin)[complete].tolist())
    p90 = float(np.quantile(completed,.9))
    threshold = int(np.ceil(1.3*p90))
    require(1 < threshold <= MAX_AGE and threshold < CLIP-WARMUP,
            "The native expert neutral tail is not identifiable inside the frozen lattice and clip")
    return dict(complete_labeled_runs=len(completed), expert_p90_decisions=p90, threshold_decisions=threshold)


def batch(rows, starts, device):
    offsets = np.arange(CLIP)
    sample = [[row[name][start[:,None]+offsets] for name in ("features","base","previous","chosen","ages")]
              for row,start in zip(rows,starts,strict=True)]
    return tuple(torch.cat(data).to(device) for data in zip(*sample,strict=True))


def shown(model, variant, x, base, previous, age):
    return model(x,base,previous,age) if variant == "asymmetric" else scalar_forward(model,x,base,previous,age)


def exact_transitions(model, variant, x, base):
    profiles = MAX_AGE if variant == "asymmetric" else 1
    coords = (torch.arange(9,device=x.device).repeat_interleave(profiles),
              torch.arange(1,profiles+1,device=x.device).repeat(9))
    count = 9*profiles
    n,t = x.shape[:2]
    lp = shown(model, variant, x.flatten(0,1).repeat_interleave(count,0),
               base.flatten(0,1).repeat_interleave(count,0),
               coords[0].repeat(n*t),coords[1].repeat(n*t)).reshape(n,t,9,profiles,9)
    return lp.exp().expand(-1,-1,-1,MAX_AGE,-1)


def propagation(probability, previous, age, tau):
    """Advance exact direction and elapsed-state mass without synthetic directions or sampling."""
    n,t,d,a,_ = probability.shape
    device = probability.device
    index = torch.arange(d,device=device)
    allowed_change = ~torch.eye(d,dtype=torch.bool,device=device)[:,None,:]
    current = F.one_hot(previous.long()*a+age.long().clamp(1,a)-1,d*a).reshape(n,d,a).to(probability.dtype)
    prior_mass = current.sum((-1,-2))
    tail_known = probability.new_zeros(n,a)
    preserved, neutral, births, long_runs, exits_by_age = [],[],[],[],[]
    maximum_error = probability.new_zeros(())
    for step,conditional in enumerate(probability.unbind(1)):
        probability_same = conditional[:,index,:,index].transpose(0,1)
        incoming = current[...,None]*conditional
        moved = incoming.masked_fill(~allowed_change,0)
        switched = moved.sum((1,2))
        staying = current*probability_same
        current = torch.cat((switched[...,None],staying[:,:,:-2],
                             staying[:,:,-2:].sum(2,keepdim=True)),dim=-1)
        maximum_error = torch.maximum(maximum_error, (current.sum((-1,-2))-prior_mass).abs().max())
        tail_stay = tail_known*probability_same[:,NEUTRAL]
        newly_eligible = WARMUP <= step <= t-tau
        started = switched[:,NEUTRAL] if newly_eligible else switched[:,NEUTRAL]*0
        crossed = tail_stay[:,tau-2]
        tail_known = torch.cat((started[:,None],tail_stay[:,:-2],tail_stay[:,-2:].sum(1,keepdim=True)),dim=1)
        if step >= WARMUP:
            preserved.append(switched.sum(1))
            neutral.append(current[:,NEUTRAL,:].sum(1))
            births.append(started)
            long_runs.append(crossed)
            exits_by_age.append((moved.sum(-1).sum(1)-moved[:,NEUTRAL].sum(-1)))
    return dict(switch=torch.stack(preserved,1).mean(1), neutral=torch.stack(neutral,1).mean(1),
                neutral_starts=torch.stack(births,1).sum(1), neutral_crossings=torch.stack(long_runs,1).sum(1),
                moving_exits_by_age=torch.stack(exits_by_age,1).sum(1),
                maximum_mass_error=maximum_error)


def observed(previous, target, age, tau):
    valid = target[:,WARMUP:] != previous[:,WARMUP:]
    neutral = target[:,WARMUP:]==NEUTRAL
    starts = (previous[:,WARMUP:CLIP-tau+1]!=NEUTRAL)&(target[:,WARMUP:CLIP-tau+1]==NEUTRAL)
    tail = (target[:,WARMUP:].unfold(1,tau,1)==NEUTRAL).all(2)
    age_onehot = F.one_hot(age[:,WARMUP:].clamp(1,MAX_AGE)-1,MAX_AGE)
    exits = valid&(previous[:,WARMUP:]!=NEUTRAL)
    return dict(switch=valid.float().mean(1), neutral=neutral.float().mean(1),
                neutral_starts=starts.sum(1), neutral_crossings=(starts&tail).sum(1),
                moving_exits_by_age=(age_onehot*exits[...,None]).sum(1))


def collapse(r):
    counts = r["moving_exits_by_age"].sum(0)
    cdf = counts.cumsum(0)/counts.sum().clamp_min(1e-8)
    moments = dict(switch=r["switch"].mean(),neutral=r["neutral"].mean(),
                   neutral_survival=r["neutral_crossings"].sum()/r["neutral_starts"].sum().clamp_min(1e-8),
                   moving_cdf=cdf)
    return moments


def constrain(predicted, actual):
    absolute = torch.stack([predicted[k]-actual[k] for k in ("switch","neutral")])
    tails = predicted["neutral_survival"]-TAIL_RATE
    cdf = (predicted["moving_cdf"]-actual["moving_cdf"])[[i-1 for i in MOVING_CDF]]
    return torch.cat((absolute-RATE_TOLERANCE,-absolute-RATE_TOLERANCE,tails[None],cdf-CDF_TOLERANCE,-cdf-CDF_TOLERANCE))


def gradient_probe(groups, model, variant, tau, device):
    n = 2
    x,b,p,y,a = batch(groups[:n],[r["clips"]["whole_stage1"][:1] for r in groups[:n]],device)
    prediction = propagation(exact_transitions(model,variant,x,b),p[:,0],a[:,0],tau)
    require(float(prediction["maximum_mass_error"].detach()) < 2e-5, "Differentiable propagation lost native direction probability mass")
    objectives = (prediction["switch"].sum(), prediction["neutral_crossings"].sum(),
                  (prediction["moving_exits_by_age"]*torch.arange(1,MAX_AGE+1,device=device)).sum())
    gradients = {}
    for i,(name,loss) in enumerate(zip(("switch","neutral_survival","moving_duration"),objectives,strict=True)):
        g = torch.autograd.grad(loss,tuple(model.parameters()),retain_graph=i+1<len(objectives), allow_unused=False)
        length = float(torch.sqrt(sum(x.square().sum() for x in g)))
        require(np.isfinite(length) and length>0, "An exact original likelihood moment has no learning gradient")
        gradients[name] = length
    # A point mass of known original actions must reproduce the audited native measurements exactly.
    native = F.one_hot(y,9).float()[:,:,None,None,:].expand(-1,-1,9,MAX_AGE,-1)
    direct = observed(p,y,a,tau)
    potential = propagation(native,p[:,0],a[:,0],tau)
    for name in direct:
        torch.testing.assert_close(potential[name], direct[name].float(), atol=1e-6, rtol=0)
    return dict(authentic_clips=n,max_probability_mass_error=float(prediction["maximum_mass_error"].detach()),
                gradient_norms=gradients, deterministic_original_teacher_matches_all_moments=True)


def tune(groups, model, variant, tail, device, updates):
    model.to(device).train()
    tau = tail["threshold_decisions"]
    rng = np.random.default_rng(SEED)
    active = [scope for scope in PHASES if all(len(r["clips"][scope]) for r in groups)]
    dual = {phase: torch.zeros(K,device=device) for phase in active}
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.02)
    logs = []
    with torch.set_grad_enabled(True):
        for step in range(1, updates+1):
            phase = active[(step-1)%len(active)]
            chosen = [rng.choice(row["clips"][phase],1,replace=False) for row in groups]
            x,b,p,y,a = batch(groups,chosen,device)
            stats = propagation(exact_transitions(model,variant,x,b),p[:,0],a[:,0],tau)
            violation = constrain(collapse(stats),collapse(observed(p,y,a,tau)))
            match = shown(model,variant,x.flatten(0,1),b.flatten(0,1),p.flatten(),a.flatten())
            nll = -match.gather(1,y.reshape(-1,1)).mean()
            # ReLU projection keeps both sides of rate constraints and a one-sided tail constraint.
            loss = nll + (dual[phase]*violation).mean() + 30*violation.relu().square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            with torch.no_grad():
                dual[phase].add_(.15*violation.detach()).clamp_(0,12)
            if step in (1,updates) or step%30 == 0:
                require(torch.isfinite(loss) and stats["maximum_mass_error"] < 2e-5, "Rollout moment fit became nonfinite")
                logs.append(dict(step=step, phase=phase, total=float(loss.detach()),teacher_nll=float(nll.detach()),
                                 maximum_mass_error=float(stats["maximum_mass_error"].detach()),
                                 violations=violation.detach().cpu().tolist()))
    return model.cpu().eval(), dict(active_train_phases=active,trace=logs,
                                   final_duals={phase:value.cpu().tolist() for phase,value in dual.items()})


def nonoverlapping(starts):
    keep = []
    for j in starts:
        if not keep or j >= keep[-1]+CLIP:
            keep.append(j)
    return np.array(keep,dtype=np.int64)


def render_moments(x, y):
    def p(r):
        shaped = collapse(r)
        cdf = shaped.pop("moving_cdf").cpu().numpy()
        median = int(np.searchsorted(cdf,.5)+1)*HORIZON if r["moving_exits_by_age"].sum()>0 else None
        return dict(**{k:float(v) for k,v in shaped.items()},
                    moving_cdf=[float(cdf[i-1]) for i in MOVING_CDF], moving_median_native_ticks=median,
                    neutral_starts=float(r["neutral_starts"].sum()), moving_ends=float(r["moving_exits_by_age"].sum()))
    actual, fit = p(y),p(x)
    return dict(actual=actual, prediction=fit, neutral_error=abs(fit["neutral"]-actual["neutral"]),
                switch_error=abs(fit["switch"]-actual["switch"]),
                maximum_moving_cdf_error=float(max(abs(a-b) for a,b in zip(fit["moving_cdf"],actual["moving_cdf"],strict=True))))


def evaluation(row, models, tail, device):
    tau = tail["threshold_decisions"]
    results = {}
    with torch.inference_mode():
        teacher = teacher_metrics(row,{name:lambda x,b,p,a,model=model,variant=variant: shown(model,variant,x,b,p,a)
                                       for name,(model,variant) in models.items()})
        for phase in PHASES:
            starts = nonoverlapping(row["clips"][phase])
            if not len(starts):
                continue
            x,b,p,y,a = batch([row],[starts],device)
            native = observed(p,y,a,tau)
            moments = {}
            for name,(model,variant) in models.items():
                model.to(device)
                parts = [propagation(exact_transitions(model,variant,s,z),g[:,0],h[:,0],tau)
                         for s,z,g,h in zip(x.split(8),b.split(8),p.split(8),a.split(8),strict=True)]
                prediction = {k:torch.cat([part[k] for part in parts]) for k in native}
                moments[name] = render_moments(prediction,native)
                model.cpu()
            results[phase] = dict(clips=len(starts), ticks_enrolled=[[int(row["ticks"][i]),int(row["ticks"][i+CLIP-1])] for i in starts],
                                  evaluated_after_burnin=len(starts)*(CLIP-WARMUP), moment_models=moments)
    return dict(author=row["author"],source_id=row["source_id"],tail_definition=tail,teacher=teacher,contiguous_clips=results)


def foldwise_gate(folds):
    out = {}
    for phase in PHASES:
        exposed = [r for r in folds if phase in r["contiguous_clips"]]
        result = dict(independent_authors=len(exposed),clips=sum(r["contiguous_clips"][phase]["clips"] for r in exposed), arms={})
        for name in ("asymmetric_start","scalar_start","asymmetric_constrained","scalar_constrained"):
            measured = [r["contiguous_clips"][phase]["moment_models"][name] for r in exposed]
            neutral = float(np.mean([r["prediction"]["neutral"]-r["actual"]["neutral"] for r in measured]))
            switch = float(np.mean([r["prediction"]["switch"]-r["actual"]["switch"] for r in measured]))
            nll = float(np.mean([r["teacher"][phase][name]["nll"] for r in exposed]))
            before = name.split("_")[0]+"_start"
            base_nll = float(np.mean([r["teacher"][phase][before]["nll"] for r in exposed]))
            duration_diff = [abs(r["prediction"]["moving_median_native_ticks"]-r["actual"]["moving_median_native_ticks"])
                             for r in measured if r["prediction"]["moving_median_native_ticks"] and r["actual"]["moving_median_native_ticks"]]
            tails = [r["prediction"]["neutral_survival"] for r in measured if r["actual"]["neutral_starts"]>0]
            tail = float(np.mean(tails)) if tails else None
            cdf = float(np.mean([r["maximum_moving_cdf_error"] for r in measured]))
            result["arms"][name]=dict(neutral_bias=neutral,switch_bias=switch,teacher_nll=nll,teacher_delta=nll-base_nll,
                neutral_survival=tail, moving_cdf_mean_max_error=cdf,mean_moving_median_error_native_ticks=float(np.mean(duration_diff)),
                author_macro_absolute_switch_error=float(np.mean([r["switch_error"] for r in measured])),
                author_macro_absolute_neutral_error=float(np.mean([r["neutral_error"] for r in measured])),
                all_requested_gates=bool(len(exposed)==8 and max(abs(neutral),abs(switch))<=RATE_TOLERANCE and
                     tail is not None and tail<=TAIL_RATE and cdf<=CDF_TOLERANCE and np.mean(duration_diff)<=4 and nll-base_nll<=TEACHER_TOLERANCE))
        out[phase]=result
    return out


def run(args):
    import copy

    require((sha(args.parent),sha(args.archived_scalar),sha(args.audit)) == (PARENT,ARCHIVED_SCALAR,DWELL_AUDIT),
            "Frozen original sources changed")
    args.output.mkdir()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    started = time.monotonic()
    audit = json.loads(args.audit.read_bytes())
    groups = load_groups(args,audit)
    for row in groups:
        row["clips"] = clips(row)
    protocol = dict(role="train-only motion diagnostic",source_feature_sha256=FEATURE_CACHE,
                    parent_sha256=PARENT,code_sha256=sha(Path(__file__)),seed=SEED,
                    groups=[dict(author=g["author"],source_id=g["source_id"],real_native_ticks=len(g["ticks"]),
                                 possible_clip_starts={k:len(v) for k,v in g["clips"].items()}) for g in groups],
                    actions_before_gradient_clip=CLIP,burn_in=WARMUP,updates_per_fit=UPDATES,
                    native_ticks_per_decision=HORIZON,max_dwell_decisions=MAX_AGE,
                    rate_tolerance=RATE_TOLERANCE,neutral_tail_probability_cap=TAIL_RATE,
                    neutral_tail_threshold="Ceiling of 1.3×P90 of complete original neutral runs in the seven training authors. Count only new eligible runs with full possible follow-up in each clip.",
                    moving_dwell_CDF_decision_points=list(MOVING_CDF),mean_max_cdf_tolerance=CDF_TOLERANCE,
                    moving_median_tolerance_native_ticks=4,teacher_nll_preservation_tolerance=TEACHER_TOLERANCE,
                    accelerator=str(device),held_original_inputs=0,
                    policy_history="Expected propagation starts once from the authentic original previous action and age. Remaining native decisions telescope over the learned state distribution.",
                    same_fold_scalar_and_asymmetric=True)
    write(args.output/"protocol.json",protocol)
    smoke = gradient_probe(groups,fit(groups[2:],"asymmetric")[0].to(device),"asymmetric",
                           expert_neutral_tail(groups[2:])["threshold_decisions"],device)
    write(args.output/"gradient-probe.json",smoke)
    print(json.dumps(dict(gradient_probe=smoke)),flush=True)
    if args.probe_only:
        return
    folds = []
    for held in groups:
        seven = [r for r in groups if r is not held]
        tail = expert_neutral_tail(seven)
        models, losses = {},{}
        for room in ("scalar","asymmetric"):
            own, _ = fit(seven,room)
            fine, logs = tune(seven,copy.deepcopy(own),room,tail,device,UPDATES)
            models[room+"_start"] = own,room
            models[room+"_constrained"] = fine,room
            losses[room]=logs
        row = evaluation(held,models,tail,device)
        row.update(training_author_ids=[r["source_id"] for r in seven],losses=losses)
        folds.append(row)
        print(json.dumps(dict(author=held["author"],scope_counts={k:v["clips"] for k,v in row["contiguous_clips"].items()},
            whole_MAE={k:(v["switch_error"],v["neutral_error"]) for k,v in row["contiguous_clips"]["whole_stage1"]["moment_models"].items()})),flush=True)
    scores = foldwise_gate(folds)
    print(json.dumps(dict(folds_complete=len(folds),gate=scores)),flush=True)
    tail = expert_neutral_tail(groups)
    asymmetric,_ = fit(groups,"asymmetric")
    scalar,_ = fit(groups,"scalar")
    constrained, history = tune(groups,asymmetric,"asymmetric",tail,device,UPDATES)
    parent = torch.jit.load(str(args.parent)).eval()
    archived = torch.jit.load(str(args.archived_scalar)).eval()
    probes = np.concatenate([row["export_probe"][:3] for row in groups])
    candidate = export(parent,constrained,probes,args.output/"policy-shadow.ts")
    native = shadow_parent(args.wave,parent,constrained,scalar,archived,audit)
    write(args.output/"report.json",dict(role="train-only motion diagnostic",native_candidate_promotion=False,
          author_folds=folds,author_macro_gates=scores,final_all_train_tail_scope=tail,final_training=history,
          candidate=candidate,native_train_shadow=native,native_games_started=0,
          protocol_sha256=sha(args.output/"protocol.json"),elapsed_seconds=time.monotonic()-started))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("wave","parent","archived-scalar","audit","features","bank","bank-archive","second-bank","output"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--probe-only",action="store_true")
    run(parser.parse_args())
