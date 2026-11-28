"""Measure stock-to-stock capacity from actual dispatch and source-native clocks."""
import sys,json,statistics,hashlib
from pathlib import Path
def load(p):return json.loads(p.read_bytes())
def grouped(rows):
    spans=[(r["start"],r["end"])for r in rows]
    edges=sorted(set(t for span in spans for t in span))
    bins={}
    for a,b in zip(edges,edges[1:]):
        active=sum(start<=a<end for start,end in spans)
        bins[active]=bins.get(active,0.)+b-a
    union=sum(v for k,v in bins.items() if k>0)
    elapsed=edges[-1]-edges[0]
    active=sum(r["policy_wall_s"]for r in rows)
    return dict(credits=len(rows),decisions=sum(r["decisions"]for r in rows),native_playable_ticks=sum(r["ticks"]for r in rows),continuous_elapsed_s=elapsed,active_union_s=union,parallelism_seconds=bins,actual_complete_credits_per_hour=3600*len(rows)/elapsed,native_ticks_per_active_policy_second=sum(r["ticks"]for r in rows)/active,median_policy_wall_s=statistics.median(r["policy_wall_s"]for r in rows),median_nonpolicy_s=statistics.median(r["end"]-r["start"]-r["policy_wall_s"]for r in rows),strict_complete_credits=sum(r["qualified"]for r in rows),physical_credits_verified=sum(r["physical"]for r in rows))
def run(d):
    plan=load(d/"effective-four-lane-registration.json");rows=[];sources={}
    for lane in sorted(plan["pinned_lanes"]):
        p=d/("dispatch-"+lane+".ndjson")
        if not p.is_file():continue
        sources[lane]=hashlib.sha256(p.read_bytes()).hexdigest()
        dispatch=[json.loads(line)for line in p.read_text().splitlines() if line]
        for row in plan["rows"]:
            if row["lane"]!=lane:continue
            seed=row["seed"]
            marks={e["event"]:e["time"]for e in dispatch if e["seed"]==seed}
            receipt=load(d/"independent"/(str(seed)+".json"))
            raw=load(d/"raw"/str(seed)/"finished-game.json")
            rows.append(dict(seed=seed,lane=lane,host=row["host"],start=marks["launch"],end=marks["sealed"],ticks=receipt["playable_native_ticks"],decisions=receipt["sampled_actions"],qualified=receipt["qualified"],physical=receipt["physical_endpoint_verified"],policy_wall_s=raw["wall_seconds"]))
    assert len(rows)==28 and all(r["end"]-r["start"]>=r["policy_wall_s"]>0 for r in rows)
    obj=dict(source_dispatch_sha256=sources,all=grouped(rows),per_lane={l:grouped([r for r in rows if r["lane"]==l])for l in sorted(set(r["lane"]for r in rows))},definition="Host epoch times cover launch to source seal. Playable tick counts and strict/physical endpoints come from independently verified whole credits. Uninterrupted elapsed includes gaps while a host's previous tasks ran. Per-lane native rate divides by policy-worker elapsed including local actor arm/warmup. Nonpolicy seconds combine fresh setup, menu, and return/packing where measured by the launcher. Camera and machine state varied across stocks.",rows=rows)
    (d/"measured-rollout-capacity.json").write_text(json.dumps(obj,indent=2)+"\n");print(json.dumps({k:{f:round(v,2) for f,v in x.items()if f in ("actual_complete_credits_per_hour","native_ticks_per_active_policy_second","median_nonpolicy_s","median_policy_wall_s","credits")}for k,x in {"all":obj["all"],**obj["per_lane"]}.items()},indent=2))
if __name__=="__main__":run(Path(sys.argv[1]))
