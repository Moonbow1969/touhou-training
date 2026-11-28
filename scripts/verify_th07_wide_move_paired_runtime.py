"""Verify an a6e1 companion with the identical three-input causal runtime as wide Move."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.export_th07_wide_movement_root_heads import (
    GAME_REG, HIST, WIDE, bit_equal, load, ordered_inputs, runtime_cache, source, timing,
)
from scripts.fit_th07_focus_only import write
from scripts.th07_retail_fragment_intake import PARENT, require, sha


class RootHistory(nn.Module):
    def __init__(self, root):
        super().__init__()
        layers=list(root.camera.policy.children())
        self.spatial=root.camera.spatial
        self.before_pool=nn.Sequential(*layers[:2])
        self.root_pool=layers[2]
        self.trunk=nn.Sequential(*layers[3:7])
        self.action=layers[7]
        self.value=root.value

    def forward(self,camera,past,present):
        x=self.before_pool(self.spatial(camera))
        current=self.trunk(x.reshape(x.size(0),x.size(1),7,4,6,4).mean(dim=(3,5)))
        root=self.trunk(self.root_pool(x))
        movement,focus,shoot,bomb=self.action(root).split([9,2,2,2],1)
        return movement,focus,shoot,bomb,self.value(root),current


def compare(root,control,child,frames,ticks):
    params,replay,history=ordered_inputs(frames,ticks)
    disagreements=0
    max_difference=0.
    points={"camera":[],"past":[],"available":[],"frame":[],"tick":[]}
    native_cache_rows=0
    with torch.inference_mode():
        blocks=torch.arange(len(ticks)).split(64)
        zero=torch.zeros(64,3,128)
        missing=torch.zeros(64,3,dtype=torch.bool)
        for mode,pixels in (("live",params),("retrospective",replay)):
            bank=torch.cat([control(pixels[block],zero[:len(block)],missing[:len(block)])[5] for block in blocks])
            for indices in blocks:
                at=torch.as_tensor(history[indices.numpy()]).long()
                present=at>=0
                past=bank[at.clamp_min(0)]*present[:,:,None]
                camera=pixels[indices]
                a,b=control(camera,past,present),child(camera,past,present)
                require(all(bit_equal(x,y) for x,y in zip(a[:5],root(camera),strict=True))
                        and all(bit_equal(x,y) for x,y in zip(a[1:],b[1:],strict=True)),"Paired batched policy differs outside Movement")
                if mode=="live":
                    disagreements+=int((a[0].contiguous().view(torch.int32)!=b[0].contiguous().view(torch.int32)).any(1).sum())
                    max_difference=max(max_difference,float((a[0]-b[0]).abs().max()))
        for start in (0,len(ticks)-64):
            caches=[runtime_cache(actor) for actor in (control,child)]
            for i in range(start,start+64):
                nxt=[step.forward(i,int(ticks[i]),params[i,0]) for step in caches]
                a,b=[result[0] for result in nxt]
                idx=[v if v>=start else -1 for v in history[i].tolist()]
                require(all(result[1:]==(idx,idx[0]) for result in nxt),"The native runners have different causal cache inputs")
                reference=params[i:i+1] if i!=start else torch.stack((params[i,0],torch.zeros_like(params[i,0])))[None]
                require(all(bit_equal(x,y) for x,y in zip(a[:5],root(reference),strict=True))
                        and all(bit_equal(x,y) for x,y in zip(a[1:],b[1:],strict=True)),"Paired streaming policy differs outside Movement")
                native_cache_rows+=1
        for i in range(min(len(ticks),640)):
            for name,value in (("camera",params[i:i+1]),("past",torch.zeros(1,3,128)),("available",torch.zeros(1,3,dtype=torch.bool)),
                               ("frame",params[i,0]),("tick",int(ticks[i]))):
                points[name].append(value)
    return dict(rows=len(ticks),full_history=int((history>=0).all(1).sum()),streaming_batch_one_spotchecks=native_cache_rows,
                changed_movement_rows=int(disagreements),max_movement_logit_difference=max_difference),points


def export_parent(parent,output):
    require(sha(parent)==PARENT,"The a6e1 baseline changed")
    output.mkdir(exist_ok=True)
    root=torch.jit.load(str(parent),map_location="cpu").eval()
    artifact=output/"a6e1-same-cache.ts"
    if not artifact.exists():
        example=(torch.zeros(1,2,112,96),torch.zeros(1,3,128),torch.zeros(1,3,dtype=torch.bool))
        with torch.inference_mode():
            torch.jit.trace(RootHistory(root).eval(),example,strict=True).save(str(artifact))
    return root,artifact


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    expected=load(args.candidate/"report.json")
    candidate_path=args.candidate/"wide-movement-root-heads.ts"
    require(sha(args.parent)==PARENT and sha(candidate_path)==expected["frozen_torchscript_sha256"]
            and sha(args.study/"protocol.json")==expected["original_scope_sha256"]==GAME_REG
            and sha(args.fit/"wide.ts")==expected["wide_sha256"]==WIDE and sha(HIST)==expected["cache_source_sha256"],"Paired runtime custody changed")
    source_path=args.fit/"original-shadow.json"
    require(sha(source_path)==expected["prior_shadow_sha256"],"Prior 6,510 history source binding changed")
    prior={r["seed"]:r for r in load(source_path)["rows"]}
    root,artifact=export_parent(args.parent,args.output)
    child=torch.jit.load(str(candidate_path),map_location="cpu").eval()
    control=torch.jit.load(str(artifact),map_location="cpu").eval()
    examples=None
    audits=[]
    for place in load(args.study/"protocol.json")["lanes"]:
        frames,ticks,meta=source(args.study,place,prior[place["seed"]])
        verified,points=compare(root,control,child,frames,ticks)
        if examples is None:
            examples=points
        audits.append(dict(**meta,**verified))
        print(json.dumps(audits[-1]),flush=True)
    n=sum(a["full_history"] for a in audits)
    require(n==6510,"Paired runtime missed original shadow cases")
    recorded_latency=timing(root,control,child,examples)
    latency={"stateless_a6e1":recorded_latency["root"],"a6e1_same_cache":recorded_latency["wide"],"wide_movement_root_heads":recorded_latency["transplant"]}
    report=dict(role="offline causal runtime compatibility",parent_sha256=PARENT,wide_sha256=WIDE,source_protocol_sha256=GAME_REG,
                paired_companion_sha256=sha(artifact),candidate_sha256=sha(candidate_path),candidate_report_sha256=sha(args.candidate/"report.json"),
                code_sha256=sha(Path(__file__)),cache_source_sha256=sha(HIST),all_original_rows=sum(a["rows"] for a in audits),complete_histories=n,
                originals=audits,latency_cpu_ms=latency,verification="bitwise whole-set batched root outputs and paired nonmovement outputs on both arithmetic conventions; independent streaming batches of one at the opening and ending of each original",
                candidate_output_scope="Movement only, identical original cache in both arms",no_new_game_input=True)
    write(args.output/"paired-report.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","fit","candidate","study","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())
