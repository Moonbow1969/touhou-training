"""Parallel full-bank proof for the frozen RGB-free TH07 Movement-only controller pair."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.audit_th07_factorized_dwell import glyph
from scripts.export_th07_wide_movement_root_heads import (
    FIT, GAME_REG, HIST, WIDE, bit_equal, check_graph, load, ordered_inputs, runtime_cache, source, timing,
)
from scripts.fit_th07_focus_only import write
from scripts.fit_th07_navigation_auxiliary import LETTY
from scripts.th07_retail_fragment_intake import PARENT, require, sha


def verify(items, frames, ticks, gpu, templates):
    live,retro,prior=ordered_inputs(frames,ticks)
    rows=torch.arange(len(ticks)).split(64)
    base,wide,candidate,companion=items
    probabilities=[]
    switched=0
    with torch.inference_mode():
        for convention,images in (("live",live),("retrospective",retro)):
            x=images.to(gpu)
            empty=torch.zeros(64,3,128,device=gpu)
            missing=torch.zeros(64,3,dtype=torch.bool,device=gpu)
            bank=torch.cat([wide(x[r],empty[:len(r)],missing[:len(r)])[5] for r in rows])
            for ids in rows:
                ix=torch.as_tensor(prior[ids.numpy()],device=gpu)
                known=ix>=0
                history=bank[ix.clamp_min(0)]*known[:,:,None]
                inp=x[ids]
                root,older,new=check_graph(base,wide,candidate,inp,history,known)
                control=companion(inp,history,known)
                require(all(bit_equal(a,b) for a,b in zip(control[:5],root,strict=True))
                        and all(bit_equal(a,b) for a,b in zip(control[1:],new[1:],strict=True)),"Companion or paired results differ outside movement")
                if convention=="live":
                    probabilities.append(torch.stack([r[1].softmax(1)[:,1] for r in (root,older,new,control)],1).cpu().numpy())
                    switched+=int((control[0].contiguous().view(torch.int32)!=new[0].contiguous().view(torch.int32)).any(1).sum())
    probs=np.concatenate(probabilities)
    valid=(prior>=0).all(1)
    witness=glyph(frames,ticks,templates)
    scopes={"all":valid,"early":valid&(ticks<2000),"middle":valid&(ticks>=2000)&(ticks<4000),"late":valid&(ticks>=4000)}
    if witness:
        t=witness["tick"]
        scopes["first_384_from_verified_letty"]=valid&(ticks>=t)&(ticks<t+384)
    return dict(all_rows=len(ticks),exact_complete_histories=int(valid.sum()),changed_move_rows=switched,verified_letty=witness,
                focus={name:dict(rows=int(mask.sum()),means=probs[mask].mean(0).tolist()) for name,mask in scopes.items() if mask.any()})


def spotcheck(items,frames,ticks):
    live,_,prior=ordered_inputs(frames,ticks)
    base,wide,candidate,companion=items
    samples={"camera":[],"past":[],"available":[],"frame":[],"tick":[]}
    with torch.inference_mode():
        for start in (0,len(frames)-40):
            caches=[runtime_cache(model) for model in (wide,candidate,companion)]
            for i in range(start,start+40):
                out=[cache.forward(i,int(ticks[i]),live[i,0]) for cache in caches]
                history=[p if p>=start else -1 for p in prior[i]]
                require(all(result[1:]==(history,history[0]) for result in out),"Actual B1 cache indices differed")
                a,b,c=[r[0] for r in out]
                f=live[i:i+1].clone()
                if i==start:
                    f[:,1].zero_()
                orig=base(f)
                require(all(bit_equal(x,y) for x,y in zip(c[:5],orig,strict=True))
                        and all(bit_equal(x,y) for x,y in zip(b[1:],c[1:],strict=True))
                        and bit_equal(a[0],b[0]),"Actual B1 cache or original output changed after export")
        for i in range(160):
            for key,x in (("camera",live[i:i+1]),("past",torch.zeros(1,3,128)),("available",torch.zeros(1,3,dtype=torch.bool)),("frame",live[i,0]),("tick",int(ticks[i]))):
                samples[key].append(x)
    return 80,samples


def run(args):
    started=time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths=(args.parent,args.fit/"wide.ts",args.candidate,args.companion)
    require(tuple(map(sha,paths))==(PARENT,WIDE,args.candidate_sha,args.companion_sha)
            and sha(args.study/"protocol.json")==GAME_REG and sha(args.fit/"report.json")==FIT,"Original libraries or roster changed")
    calibration=args.letty/"camera-template-calibration.json"
    template=args.letty/"original-letty-camera-template.npz"
    require(sha(calibration)==LETTY and sha(template)==load(calibration)["template_sha256"],"Letty glyph provenance changed")
    with np.load(template,allow_pickle=False) as ref:
        templates=(ref["name"],ref["tail"])
    prior={r["seed"]:r for r in load(args.fit/"original-shadow.json")["rows"]}
    gpu=torch.device("cuda")
    load_models=lambda device:[torch.jit.load(str(path),map_location=device).eval() for path in paths]
    g,c=load_models(gpu),load_models("cpu")
    args.output.mkdir()
    results=[]
    for original in load(args.study/"protocol.json")["lanes"]:
        frames,ticks,origin=source(args.study,original,prior[original["seed"]])
        recorded=verify(g,frames,ticks,gpu,templates)
        cpu_checks,samples=spotcheck(c,frames,ticks)
        recorded.update(**origin,stream_cpu_b1_checks=cpu_checks)
        results.append(recorded)
        print(json.dumps(recorded),flush=True)
    count=sum(r["exact_complete_histories"] for r in results)
    require(count==6510,"Expected all 6,510 authentic wide contexts")
    latencies=timing(c[0],c[1],c[2],samples)
    paired=timing(c[0],c[3],c[2],samples)
    summary={}
    for label in sorted({s for r in results for s in r["focus"]}):
        members=[r["focus"][label] for r in results if label in r["focus"]]
        n=sum(m["rows"] for m in members)
        summary[label]=dict(n=n,focus=np.average([m["means"] for m in members],axis=0,weights=[m["rows"] for m in members]).tolist())
    report=dict(status="whole-bank shadow bitwise passed; CPU streaming spotchecked",role="original cameras only, no live game launched",
                actor_sha256=dict(zip(("a6e1_root","wide","wide_movement_root_heads","a6e1_same_cache"),map(sha,paths),strict=True)),
                source_registration_sha256=GAME_REG,cache_source_sha256=sha(HIST),code_sha256=sha(Path(__file__)),
                full_rows=sum(r["all_rows"] for r in results),full_history_contexts=count,local_cpu_native_spotchecks=sum(r["stream_cpu_b1_checks"] for r in results),
                report_device_full_bank=torch.cuda.get_device_name(gpu),probability_order=["root","wide","transplant","companion"],
                proof="Bitwise cached-context equality on both live-float and retrospective integer-normalized conventions. Candidate equals wide Movement and root other actions/critic. Companion equals root and both use the same returned token.",
                actual_sources=results,scopes=summary,cpu_ms=latencies,cpu_ms_companion=paired["wide"],elapsed=time.monotonic()-started)
    write(args.output/"bank-report.json",report)
    print(json.dumps(dict(scopes=summary,cpu_ms=latencies,cpu_ms_companion=paired["wide"],elapsed=report["elapsed"])),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for i in ("parent","fit","study","letty","candidate","companion","output"):
        cli.add_argument("--"+i,type=Path,required=True)
    cli.add_argument("--candidate-sha",required=True)
    cli.add_argument("--companion-sha",required=True)
    run(cli.parse_args())
