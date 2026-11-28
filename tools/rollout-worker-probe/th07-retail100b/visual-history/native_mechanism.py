"""Post-dispatch descriptive diagnosis on native words. No policy inputs or training labels."""
from pathlib import Path
import json
import sys
import numpy as np
from score_history import sha,read,fields

BOUNDS=[("1_1999",1,1999),("2000_3999",2000,3999),("4000_5799",4000,5799)]
def load_case(case,template,repo):
    sys.path.insert(0,str(repo.resolve()))
    from scripts.audit_th07_normal_letty_reach import features,match,related
    verify=read(case/"verified.json")
    off=verify["record_offset"]
    stream=np.frombuffer((case/"record-stage1.bin").read_bytes(),dtype="<u2",offset=44).reshape(-1,2)
    native=fields(case/"native-input.csv")
    with np.load(case/"policy-trace.npz") as data:
        ix=np.searchsorted(native["ns"],data["camera_ns"],side="right")-1
        s1=native["stage"][ix]==1
        t=data["native_tick"][s1];f=data["frames"][s1];move=data["action"][s1,0]
    with np.load(template) as z:sc=match(features(f),[z["name"],z["tail"]])
    hit=related(sc,t)
    glyph=None
    if len(hit):
        i=int(hit[0]);glyph=dict(tick=int(t[i]),cosine_scores=sc[i:i+3].tolist(),camera_sha256=[__import__("hashlib").sha256(v.tobytes()).hexdigest() for v in f[i:i+3]])
    terminal=verify["stage1_native_ticks"]
    assert 0<=1+off<=terminal+off<len(stream)
    word=stream[np.arange(terminal+1)+off,0].astype(np.int32)
    direction=4+((word>>7)&1)-((word>>6)&1)+3*(((word>>5)&1)-((word>>4)&1))
    return dict(terminal=terminal,word=word,move=direction,t=t,requested_move=move,glyph=glyph,deaths=[e for e in verify["deaths"] if e["stage"]==1],source_transfer_sha256=sha(case/"source-transfer.json"))

def interval(case,start,end):
    end=min(end,case["terminal"]);begin=max(start,1)
    if end<begin:return None
    word=case["word"][begin:end+1];direction=case["move"][begin:end+1]
    at=case["t"];take=(at>=start)&(at<=end);ids=np.flatnonzero(take)
    q=case["requested_move"][take];adjacent=np.diff(at[take])==4
    return dict(first=begin,last=end,exposure_native_ticks=len(word),native_focus_ticks=int(np.count_nonzero(word&4)),native_focus_fraction=float(np.mean((word&4)!=0)),native_move_switches=int(np.sum(np.diff(direction)!=0)),native_transition_count=len(word)-1,native_move_switch_fraction=float(np.mean(np.diff(direction)!=0)) if len(word)>1 else None,requested_decisions=len(q),four_tick_decision_transitions=int(adjacent.sum()),requested_move_switches=int(((np.diff(q)!=0)&adjacent).sum()),requested_move_switch_fraction=float(np.mean((np.diff(q)!=0)[adjacent])) if adjacent.any() else None,observed_deaths=[e for e in case["deaths"] if begin<=e["tick"]<=end])

def run(root,template,repo):
    plan=read(root/"protocol.json");struct={}
    for r in plan["lanes"]:
        case=root/"raw"/f"{r['seed']}-{r['arm']}"
        if not (case/"verified.json").is_file():continue
        struct[r["seed"],r["arm"]]=load_case(case,template,repo)
    windows=[];pairs=[]
    for (seed,arm),c in struct.items():
        spans={n:interval(c,a,b) for n,a,b in BOUNDS}
        spans["after_visible_letty_384"]=interval(c,c["glyph"]["tick"],c["glyph"]["tick"]+383) if c["glyph"] else None
        windows.append(dict(seed=seed,arm=arm,source_transfer_sha256=c["source_transfer_sha256"],first_visible_letty=c["glyph"],intervals=spans,deaths_at_or_before_2000=len([v for v in c["deaths"] if v["tick"]<=2000])))
    for seed in sorted({s for s,arm in struct}):
        if any((seed,arm) not in struct for arm in ("current","wide")):continue
        x,y=struct[seed,"current"],struct[seed,"wide"];stop=min(x["terminal"],y["terminal"])
        arms={}
        for name,c in [("current",x),("wide",y)]:
            spans={n:interval(c,a,min(b,stop)) for n,a,b in BOUNDS}
            spans["common_from_start"]=interval(c,1,stop)
            if x["glyph"] and y["glyph"]:
                n=min(384,*[v["terminal"]-v["glyph"]["tick"]+1 for v in (x,y)]);g=c["glyph"]["tick"]
                spans["after_own_visible_letty_common"]=interval(c,g,g+n-1)
            else:spans["after_own_visible_letty_common"]=None
            arms[name]=spans
        pairs.append(dict(seed=seed,common_terminal_tick=stop,arms=arms))
    return dict(role="Post-dispatch original TRAIN descriptive diagnostic; no fit data",exact_glyph_template_sha256=sha(template),human_reference_native_focus_counts={"1_1999":[30,15992],"2000_3999":[5064,16000],"4000_5799":[3077,14400],"after_visible_letty_384":[2179,3072]},reference_provenance="Eight human authors. Reference numerator and denominator supplied by root's independent signed human native-word audit.",native_word_convention="Use the original application record and signed direct-observer offset. Focus is bit 0x4. Stage 1 includes t1 through last observed tick; intervals are inclusive. One switch requires consecutive in-scope native words or exact 4-tick decision pairs. No end extrapolation. Letty requires three consecutive original policy images under the frozen native nameplate matcher.",individual=windows,paired_common_original_exposure=pairs)
if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    for k in ("root","template","repo"):cli.add_argument(k,type=Path)
    a=cli.parse_args()
    (a.root/"native-focus-and-switching.json").write_text(json.dumps(run(**vars(a)),indent=2)+"\n",encoding="utf8",newline="\n")

