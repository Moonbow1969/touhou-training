"""Export the learned TH07 wide Movement head with bit-exact root outputs."""

import argparse
from collections import defaultdict
from importlib import util
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from scripts.audit_th07_factorized_dwell import glyph
from scripts.fit_th07_focus_only import write
from scripts.fit_th07_navigation_auxiliary import LETTY
from scripts.score_th07_visual_history_shadow import LAGS, load
from scripts.th07_retail_fragment_intake import PARENT, camera_rows, require, sha, table


WIDE="8c6e8cfa0a025025685c2c8f5a2f556bdbc3715bc5dca6222e012c32b8953fff"
FIT="5585972df25f7da8666d10eb90883cc2e5a5b250238116b9a10e5cf20ddf04ba"
GAME_REG="0ca41ffe1969c27606e7fb6c710e8228bf65811acfdd410a428b5d5fd1d058a3"
HEADS=(9,2,2,2)
HEAD_NAMES=("movement","focus","shoot","bomb","value","token")
HIST=Path(__file__).resolve().parents[1]/"tools/rollout-worker-probe/th07-retail100b/visual-history/visual_history.py"


class Recombined(nn.Module):
    """Share convolution while preserving both exact frozen pooling formulations."""

    def __init__(self, root, wide):
        super().__init__()
        layers=list(root.camera.policy.children())
        self.spatial=root.camera.spatial
        self.before_pool=nn.Sequential(*layers[:2])
        self.root_pool=layers[2]
        self.trunk=nn.Sequential(*layers[3:7])
        self.action=layers[7]
        self.value=root.value
        self.residual=wide.residual

    def forward(self,camera,past,present):
        z=self.before_pool(self.spatial(camera))
        current=self.trunk(z.reshape(z.size(0),z.size(1),7,4,6,4).mean(dim=(3,5)))
        root_token=self.trunk(self.root_pool(z))
        available=torch.where(present[:,:,None],past,current[:,None].expand(-1,3,-1))
        correction=self.residual(torch.cat((current[:,None],available),1)).split([9,2,2,2],1)[0]
        movement,focus,shoot,bomb=self.action(root_token).split([9,2,2,2],1)
        return movement+correction,focus,shoot,bomb,self.value(root_token),current


def bit_equal(a,b):
    return a.shape==b.shape and torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32))


def runtime_cache(model):
    spec=util.spec_from_file_location("original_visual_history",HIST)
    mod=util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    require(tuple(mod.LAGS)==LAGS,"Original decoder history clocks changed")
    return mod.VisualHistory(model)


def source(study,lane,legacy):
    folder=study/"raw"/f"{lane['seed']}-{lane['arm']}"
    receipt=folder/"source-transfer.json"
    transfer=load(receipt)
    require(lane["role"]=="train" and lane["sha256"]==PARENT and legacy["source_sha256"]==sha(receipt)
            and transfer["protocol_sha256"]==GAME_REG and all(sha(folder/name)==digest for name,digest in transfer["member_sha256"].items()),
            "Original TRAIN camera source or enrolled scope changed")
    native,controls,applied=[table(folder/name) for name in ("native-input.csv","controls.csv","applied.csv")]
    with np.load(folder/"policy-trace.npz",allow_pickle=False) as original:
        states=camera_rows(native,controls,applied,original)
        frames=original["frames"]
    require(frames.dtype==np.uint8 and np.all(states["stage"]==1) and np.all(np.diff(states["tick"])==4),
            "Exact original shadow needs continuous Stage 1 camera history")
    return frames,states["tick"],dict(seed=lane["seed"],host=lane["host"],source_sha256=sha(receipt),
                                      original_trace_sha256=sha(folder/"policy-trace.npz"),role="train")


def ordered_inputs(frames,ticks):
    loc={int(t):i for i,t in enumerate(ticks)}
    previous=np.asarray([[loc.get(int(t)-lag,-1) for lag in LAGS] for t in ticks])
    ptr=previous[:,0]
    integer_delta=np.zeros_like(frames)
    present=ptr>=0
    integer_delta[present]=np.abs(frames[present].astype(np.int16)-frames[ptr[present]].astype(np.int16)).astype(np.uint8)
    current=torch.from_numpy(frames).float()/255
    live_delta=torch.zeros_like(current)
    live_delta[present]=(current[present]-current[ptr[present]]).abs()
    live=torch.stack((current,live_delta),1)
    retrospective=torch.stack((current,torch.from_numpy(integer_delta).float()/255),1)
    return live,retrospective,previous


def check_graph(root,wide,child,camera,past,available):
    normal,older,new=root(camera),wide(camera,past,available),child(camera,past,available)
    references=(older[0],*normal[1:],older[5])
    errors=[float((a-b).abs().max()) for a,b in zip(new,references,strict=True)]
    require(all(bit_equal(a,b) for a,b in zip(new,references,strict=True)),f"Head transplant is not bitwise: {errors}")
    return normal,older,new


def audit_source(root,wide,actor,frames,ticks,metadata,prior_receipt,templates):
    camera,replay_tensor,indices=ordered_inputs(frames,ticks)
    cache=runtime_cache(actor)
    all_outputs=defaultdict(list)
    tokens=[]
    selection=(indices>=0).all(1)
    old_count=int(selection.sum())
    require(old_count==prior_receipt["scopes"]["all"]["rows"],"Original shadow decision denominator changed")
    exact_native_history=0
    benchmark={"camera":[],"past":[],"available":[],"frame":[],"tick":[]}
    with torch.inference_mode():
        for i,t in enumerate(ticks):
            lookup=indices[i]
            native_past=torch.zeros(1,3,128)
            has=torch.from_numpy((lookup>=0)[None])
            for j,k in enumerate(lookup):
                if k>=0:
                    native_past[0,j]=tokens[k]
            now=camera[i:i+1]
            heard=cache.forward(i,int(t),now[0,0])
            want,reference,new=check_graph(root,wide,actor,now,native_past,has)
            require(heard[1]==lookup.tolist() and heard[2]==int(lookup[0])
                    and all(bit_equal(a,b) for a,b in zip(heard[0],new,strict=True)),"Original live cache deviated from independent ordered decode")
            exact_native_history+=1
            tokens.append(reference[5][0].clone())
            for key,value in zip(("root","wide","transplant"),(want,reference,new),strict=True):
                all_outputs[key].append(torch.cat((value[0].softmax(1),value[1].softmax(1)[:,1:]),1)[0].numpy())
            if i<640:
                for name,value in (("camera",now),("past",native_past),("available",has),("frame",now[0,0]),("tick",int(t))):
                    benchmark[name].append(value)
        parts=torch.arange(len(frames)).split(64)
        token_anchor=torch.stack(tokens)
        empty=torch.zeros(64,3,128)
        unavailable=torch.zeros(64,3,dtype=torch.bool)
        replay_anchor=torch.cat([wide(replay_tensor[block],empty[:len(block)],unavailable[:len(block)])[5] for block in parts])
        for block in parts:
            j=indices[block.numpy()]
            lookup=torch.as_tensor(j).long()
            for pictures,token_bank in ((camera,token_anchor),(replay_tensor,replay_anchor)):
                past=token_bank[lookup.clamp_min(0)]*(lookup>=0)[:,:,None]
                check_graph(root,wide,actor,pictures[block],past,lookup>=0)
    scores={key:np.stack(value) for key,value in all_outputs.items()}
    with torch.inference_mode():
        phase=glyph(frames,ticks,templates)
    scopes={"all":selection,"early_before_2000":selection&(ticks<2000),"mid_2000_to_3999":selection&(ticks>=2000)&(ticks<4000),
            "late_from_4000":selection&(ticks>=4000)}
    if phase:
        first=phase["tick"]
        scopes["first_384_from_verified_letty"]=selection&(ticks>=first)&(ticks<first+384)
    values={}
    for name,mask in scopes.items():
        pos=np.flatnonzero(mask)
        if not len(pos):
            continue
        means={key:float(s[pos,9].mean()) for key,s in scores.items()}
        switch={key:float((1-(s[pos,:9]*s[indices[pos,0],:9]).sum(1)).mean()) for key,s in scores.items()}
        values[name]=dict(rows=len(pos),focus_probability=means,focus_tv_transplant_vs_wide=float(np.abs(scores["transplant"][pos,9]-scores["wide"][pos,9]).mean()),
                         independent_open_loop_movement_switch=switch,
                         start_end_ticks=[int(ticks[pos[0]]),int(ticks[pos[-1]])])
    return dict(**metadata,original_camera_rows=len(frames),full_history_rows=old_count,exact_native_cache_rows=exact_native_history,
                retrospective_tensor_rows=len(frames),live_vs_retrospective_signed_float_delta_max=float((camera[:,1]-replay_tensor[:,1]).abs().max()),
                verified_letty_glyph=phase,scopes=values),benchmark


def timing(root,wide,actor,data):
    blocks=dict(root=root,wide=wide,transplant=actor)
    answer={}
    def record(samples):
        return dict(n=len(samples),median_ms=float(np.median(samples)),p95_ms=float(np.quantile(samples,.95)),p99_ms=float(np.quantile(samples,.99)))
    with torch.inference_mode():
        for name,model in blocks.items():
            solo=[]
            cached=[]
            stream=runtime_cache(model) if name!="root" else None
            before=None
            for i in range(len(data["tick"])):
                camera,past,present=[data[k][i] for k in ("camera","past","available")]
                ts=time.perf_counter_ns()
                if name=="root":
                    model(camera)
                else:
                    model(camera,past,present)
                elapsed=(time.perf_counter_ns()-ts)/1e6
                if i>=40:
                    solo.append(elapsed)
                raw,tick=data["frame"][i],data["tick"][i]
                ts=time.perf_counter_ns()
                if stream is not None:
                    stream.forward(i,tick,raw)
                else:
                    difference=(raw-before).abs() if before is not None else torch.zeros_like(raw)
                    model(torch.stack((raw,difference))[None])
                elapsed=(time.perf_counter_ns()-ts)/1e6
                before=raw
                if i>=40:
                    cached.append(elapsed)
            answer[name]=dict(bare_forward=record(solo),causal_cache_and_forward=record(cached))
    return answer


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started=time.monotonic()
    require(sha(args.parent)==PARENT and sha(args.fit/"wide.ts")==WIDE and sha(args.fit/"report.json")==FIT
            and sha(args.study/"protocol.json")==GAME_REG,"Signed root, wide fit or original source registry changed")
    earlier_path=args.fit/"original-shadow.json"
    earlier=load(earlier_path)
    require(earlier["actors"]["wide"]==WIDE and earlier["original_scope_sha256"]==GAME_REG and earlier["training_report_sha256"]==FIT,
            "Original 6,510-camera shadow binding changed")
    root,wide=(torch.jit.load(str(p),map_location="cpu").eval() for p in (args.parent,args.fit/"wide.ts"))
    a,b=root.state_dict(),wide.parent.state_dict()
    require(root.code==wide.parent.code and a.keys()==b.keys() and all(bit_equal(a[k],b[k]) for k in a),"Wide embedded original differs from root")
    cal=args.letty/"camera-template-calibration.json"
    image=args.letty/"original-letty-camera-template.npz"
    require(sha(cal)==LETTY and sha(image)==load(cal)["template_sha256"],"Letty glyph calibration changed")
    with np.load(image,allow_pickle=False) as f:
        templates=f["name"],f["tail"]
    args.output.mkdir()
    export=args.output/"wide-movement-root-heads.ts"
    sample=(torch.zeros(1,2,112,96),torch.zeros(1,3,128),torch.zeros(1,3,dtype=torch.bool))
    with torch.inference_mode():
        torch.jit.trace(Recombined(root,wide).eval(),sample,strict=True).save(str(export))
    actor=torch.jit.load(str(export),map_location="cpu").eval()
    previous={v["seed"]:v for v in earlier["rows"]}
    results=[]
    benchmark=None
    for lane in load(args.study/"protocol.json")["lanes"]:
        receipt=previous[lane["seed"]]
        frames,ticks,meta=source(args.study,lane,receipt)
        measured,examples=audit_source(root,wide,actor,frames,ticks,meta,receipt,templates)
        if benchmark is None:
            benchmark=examples
        results.append(measured)
        print(json.dumps(measured),flush=True)
    n=sum(r["full_history_rows"] for r in results)
    require(n==6510,"Expected all 6,510 original complete history contexts")
    pooled={}
    for scope in sorted({s for r in results for s in r["scopes"]}):
        rows=[r["scopes"][scope] for r in results if scope in r["scopes"]]
        mass=sum(r["rows"] for r in rows)
        pooled[scope]=dict(rows=mass,originals=len(rows),focus_probability={arm:sum(r["rows"]*r["focus_probability"][arm] for r in rows)/mass for arm in ("root","wide","transplant")},
                           focus_tv_transplant_vs_wide=sum(r["rows"]*r["focus_tv_transplant_vs_wide"] for r in rows)/mass)
    latency=timing(root,wide,actor,benchmark)
    report=dict(role="TRAIN-source camera shadow only, frozen heads and no live inputs",root_sha256=PARENT,wide_sha256=WIDE,
                wide_fit_sha256=FIT,original_scope_sha256=GAME_REG,prior_shadow_sha256=sha(earlier_path),script_sha256=sha(Path(__file__)),
                frozen_torchscript_sha256=sha(export),stage_camera_sha256=LETTY,cache_source_sha256=sha(HIST),
                compatible_input="(float32[N,2,112,96] normalized camera with causal absolute t−4 difference; float32[N,3,128] tokens; bool[N,3] present)",
                compatible_output="movement:9, root focus:2, root shoot:2, root bomb:2, root critic:1, current wide token:128",
                originals=results,full_history_rows=n,all_physical_camera_rows=sum(r["original_camera_rows"] for r in results),
                benchmarks=latency,benchmark_conditions=dict(torch=torch.__version__,device="batch-one local Windows CPU",torch_threads=1,warmup=40,
                    excludes="native camera, packet transfer, sampling and input application"),
                output_bitwise_reference=dict(movement="wide",focus="root",shoot="root",bomb="root",value="root",token="wide"),
                precision="float32 bit-pattern equality for matching rows and batch sizes on local CPU; streaming float subtraction cache and independently verified retrospective integer differences are both tested",
                scopes=pooled,elapsed_seconds=time.monotonic()-started,native_cases_launched=0)
    write(args.output/"report.json",report)
    print(json.dumps(dict(sha256=sha(export),scopes=pooled,elapsed_seconds=report["elapsed_seconds"],benchmarks=latency)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","fit","study","letty","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())
