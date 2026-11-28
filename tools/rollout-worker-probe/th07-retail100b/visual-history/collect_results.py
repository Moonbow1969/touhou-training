"""Stage the two-pair original evidence for public reproduction, withholding game assets."""
from pathlib import Path
import json,hashlib,zipfile,time,shutil
from concurrent.futures import ThreadPoolExecutor
from score_history import score,sha,read
D=Path("outputs/touhou-vision-261126")
S=D/"th07-visual-history-sft-original"
FIT=D/"th07-visual-history-motion-focus"
ROOT=D/"chained-six-game-ppo/policy/policy.ts"
W=Path(__file__).parent

def write(p,doc):
    pending=p.with_suffix(".pending");pending.write_text(json.dumps(doc,indent=2)+"\n",encoding="utf8",newline="\n");pending.replace(p)
def run():
    plan=read(S/"protocol.json");rows=plan["lanes"]
    assert len(rows)==4 and len({(r["seed"],r["host"]) for r in rows})==2
    index={}
    deadline=time.monotonic()+2500
    while len(index)<4 and time.monotonic()<deadline:
        for r in rows:
            k=f"{r['seed']}-{r['arm']}";case=S/"raw"/k
            if k in index or not (case/"source-transfer.json").is_file():continue
            proof=score(case,S/"protocol.json",FIT/(r["arm"]+".ts"),ROOT)
            (S/"independent").mkdir(exist_ok=True);write(S/"independent"/(k+".json"),proof)
            index[k]=proof
            print(k,proof.get("stage1_native_ticks"),proof.get("original_strict"),proof.get("max_abs_logp_error"),flush=True)
        if len(index)<4:time.sleep(4)
    assert len(index)==4
    result=[]
    for seed in sorted({r["seed"] for r in rows}):
        x,y=index[f"{seed}-current"],index[f"{seed}-wide"]
        has=x["known_endpoint"] and y["known_endpoint"]
        result.append(dict(seed=seed,host=x["host"],both_endpoints=has,both_strict=has and x["original_strict"] and y["original_strict"],difference_wide_minus_current_stage1_ticks=y["stage1_native_ticks"]-x["stage1_native_ticks"] if has else None))
    doc=dict(role="train witnesses",independent_original_seeds=2,physical_games=4,source_registry=sha(S/"protocol.json"),outcomes=list(index.values()),pairs=result,additional_optimizer_rows=0)
    write(S/"results.json",doc)
    print("FINAL",[(r["seed"],r["difference_wide_minus_current_stage1_ticks"]) for r in result],flush=True)
    public=Path("work/th14-rl/results/2026-11-26-original-camera-training")/S.name;public.mkdir(parents=True,exist_ok=True)
    code=Path("work/th14-rl/tools/rollout-worker-probe/th07-retail100b/visual-history");code.mkdir(parents=True,exist_ok=True)
    files=["visual_history.py","patch_worker.py","score_history.py","collect_results.py","accelerator-history-worker.py","endeavor-history-worker.py","accelerator-pair.py","endeavor-pair.py"]
    for n in files:shutil.copyfile(W/n,code/n)
    md=["# TH07 two-pair visual-history runtime witness","",
        "Each original Normal Reimu A Game Start sampled all four action heads. The current actor and wide actor each have their own frozen Movement and Focus residual. Shoot, Bomb and value share the parent outputs. The wide actor uses available camera features at exact ages of 4, 12 and 24 original ticks. All missing features use the current image embedding inside the model. The native clock determines packet order only.","",
        "| Host | Original seed | Actor | Stage 2 | Stage 1 ticks | First miss tick | Bombs used | Exact full control windows |","|---|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        v=index[f"{r['seed']}-{r['arm']}"]
        if not v["known_endpoint"]:
            md.append(f"| {r['host']} | {r['seed']} | {r['arm']} | Unknown | — | — | — | — |");continue
        first=v["first_stage1_death"] or {}
        md.append(f"| {r['host'].title()} | {r['seed']} | {r['arm']} | {int(v['stage2'])} | {v['stage1_native_ticks']} | {first.get('native_tick',first.get('tick','—'))} | {v['actual_bombs']} | {v['exact_four_windows']}/{v['full_windows']} |")
    md+=["","The two controller seeds were assigned to different hosts with reversed arm order. The game’s own RNG was uncontrolled. These four ordinary originals test runtime feasibility and give descriptive outcomes. Two pairs are too few to estimate a reliable capability difference. Earlier replay-author folds were used to select these actor exports.","","[Raw original camera, action, returned-token and terminal records](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-visual-history-two-train-pairs.zip)",""]
    (S/"README.md").write_text("\n".join(md),encoding="utf8",newline="\n")
    asset=S/"th07-visual-history-two-train-pairs.zip"
    with zipfile.ZipFile(asset,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for n in ("schedule.json","protocol.json","results.json","README.md"):z.write(S/n,n)
        for k in index:
            for n in (S/"raw"/k).iterdir():
                if n.is_file():z.write(n,"raw/"+k+"/"+n.name)
            z.write(S/"independent"/(k+".json"),"independent/"+k+".json")
        for n in files:z.write(W/n,"runtime/"+n)
    with zipfile.ZipFile(asset) as z:assert z.testzip() is None
    write(S/"archive.json",dict(asset=asset.name,bytes=asset.stat().st_size,sha256=sha(asset),results_sha256=sha(S/"results.json")))
    for n in ("archive.json","protocol.json","schedule.json","results.json","README.md"):shutil.copyfile(S/n,public/n)
    shutil.copytree(S/"independent",public/"independent",dirs_exist_ok=True)
if __name__=="__main__":run()

