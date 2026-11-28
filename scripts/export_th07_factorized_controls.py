"""Freeze and shadow-score the supervised movement and Focus residuals."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.fit_th07_focus_only import write
from scripts.fit_th07_stage1_movement_head import hidden
from scripts.th07_retail_fragment_intake import PARENT, require, sha


def signed_camera_sources(wave, expected):
    registration = wave/"protocol.json"
    require(sha(registration) == expected, "Wrong original training wave registration")
    plan = json.loads(registration.read_bytes())
    for row in plan["lanes"]:
        folder = wave/"raw"/f"{row['seed']}-parent"
        require(row["role"] == "train" and row["sha256"] == PARENT, "Writer received non-training footage")
        stamp = json.loads((folder/"source-transfer.json").read_bytes())
        require(stamp["seed"] == row["seed"] and stamp["protocol_sha256"] == expected, "Wrong original training source")
        for name in ("disposition.json","verified.json","policy-trace.npz"):
            require(sha(folder/name) == stamp["member_sha256"][name], "Original policy or native disposition changed")
        evidence = json.loads((folder/"verified.json").read_bytes())
        require(evidence["passed"], "An original camera rollout failed its exact native audit")
        with np.load(folder/"policy-trace.npz",allow_pickle=False) as file:
            ticks = file["native_tick"]
            frames = file["frames"]
            idx = np.flatnonzero(np.diff(ticks) == 4)+1
        yield row["seed"], ticks[idx], frames[idx], frames[idx-1], stamp["member_sha256"]["policy-trace.npz"]


def moments(move, focus):
    pm = move.softmax(1).double()
    pf = focus.softmax(1)[:, 1].double()
    # Direction four is the neutral categorical action in the existing actor.
    return torch.column_stack((1-pm[:,4],pf,(1-pm[:,4])*pf,pm[:,3]+pm[:,5]))


def shadow(before, after, model, source):
    seed,ticks,frames,prior,digest = source
    previous = torch.from_numpy(prior)
    current = torch.from_numpy(frames)
    difference = (current.short()-previous.short()).abs().byte()
    batches = torch.stack((current,difference), dim=1).split(128)
    parent_means, new_means, changed = [],[],[]
    residual = model["factorized"]
    worst = 0.0
    with torch.inference_mode():
        for i,pixels in enumerate(batches):
            x = pixels.float()/255
            old = before(x)
            new = after(x)
            require(all(torch.equal(old[k],new[k]) for k in (2,3,4)), "Shoot, Bomb or value outputs changed")
            if i == 0 or i == len(batches)-1:
                features = hidden(before,x).double()
                target = torch.cat(old[:2],dim=1).double()
                target += ((features-model["center"])/model["scale"])@residual["coeff"]+residual["bias"]
                observed = torch.cat(new[:2],dim=1).double()
                error = (observed-target).abs().max()
                require(float(error)<3e-5, "Folded candidate disagrees with supervised readout")
                worst = max(worst,float(error))
            parent_means.append(moments(old[0],old[1]))
            new_means.append(moments(new[0],new[1]))
            changed.append(torch.column_stack(tuple(old[k].argmax(1)!=new[k].argmax(1) for k in (0,1))))
    a,b,changed_heads = torch.cat(parent_means),torch.cat(new_means),torch.cat(changed)
    slices = ((0,2000),(2000,4000),(4000,6000),(6000,int(ticks[-1])+1))
    variables = ("moving_probability","focus_probability","moving_and_focus_probability","horizontal_probability")
    bounds = {}
    for start,end in slices:
        mask = torch.from_numpy((ticks>=start)&(ticks<end))
        if mask.any():
            bounds[str(start)] = dict(n=int(mask.sum()),
                                      parent_mean=dict(zip(variables,a[mask].mean(0).tolist(),strict=True)),
                                      factorized_mean=dict(zip(variables,b[mask].mean(0).tolist(),strict=True)),
                                      movement_argmax_change=int(changed_heads[mask,0].sum()),
                                      focus_argmax_change=int(changed_heads[mask,1].sum()))
    return dict(seed=seed,source_policy_trace_sha256=digest, paired_camera_contexts=len(ticks),
                max_export_logit_error=worst, after_legacy_camera_clocks=bounds)


def run(study,parent,wave,expected):
    torch.set_num_threads(2)
    started = time.monotonic()
    fit_path = study/"joint-fit.json"
    fit = json.loads(fit_path.read_bytes())
    state = study/"joint-fit-state.pt"
    require(sha(state) == fit["archive_sha256"] and sha(parent) == PARENT, "Wrong supervised or parent state")
    model = torch.load(state,map_location="cpu",weights_only=True)
    before = torch.jit.load(str(parent),map_location="cpu").eval()
    exported = torch.jit.load(str(parent),map_location="cpu").eval()
    layer = list(exported.camera.policy.children())[-1]
    residual = model["factorized"]
    affine = residual["coeff"]/model["scale"][:, None]
    offset = residual["bias"]-model["center"]@affine
    with torch.no_grad():
        layer.weight[:11].add_(affine.T.to(layer.weight.dtype))
        layer.bias[:11].add_(offset.to(layer.bias.dtype))
    output = study/"factorized-motion-focus-shadow.ts"
    require(not output.exists(),"Original shadow checkpoint already freezes this comparison")
    exported.save(str(output))
    after = torch.jit.load(str(output),map_location="cpu").eval()
    old_parameters = dict(before.named_parameters())
    for name, parameter in after.named_parameters():
        comparable = slice(11,None) if name in {"camera.policy.7.weight","camera.policy.7.bias"} else slice(None)
        require(torch.equal(parameter[comparable],old_parameters.pop(name)[comparable]),f"Frozen weight changed: {name}")
    require(not old_parameters,"Shared original architecture differs")
    report = dict(role="train shadow",parent_sha256=PARENT,fit_sha256=sha(fit_path),checkpoint_sha256=sha(output),
                  official_human_windows=20444,signed_original_wave_sha256=expected,
                  inputs="Same passive legacy frames acquired using the frozen parent. Candidate heads were evaluated without sending inputs.",
                  unchanged_output_heads=["Shoot","Bomb","value"], per_original=[])
    for source in signed_camera_sources(wave,expected):
        event = shadow(before,after,model,source)
        report["per_original"].append(event)
        print(json.dumps(event),flush=True)
    report["authentic_policy_own_contexts"] = sum(row["paired_camera_contexts"] for row in report["per_original"])
    report["runtime_seconds"] = time.monotonic()-started
    write(study/"factorized-motion-focus-shadow.json",report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("study","parent","wave"):
        cli.add_argument(arg,type=Path)
    cli.add_argument("expected")
    run(**vars(cli.parse_args()))
