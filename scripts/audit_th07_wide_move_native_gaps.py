"""Prove equal causal preprocessing across the pair on a physically missed capture."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch

from scripts.export_th07_wide_movement_root_heads import LAGS, WIDE, bit_equal, runtime_cache
from scripts.fit_th07_focus_only import write
from scripts.score_th07_live_rgb_position_external import ARCHIVE, SEED, archived
from scripts.th07_retail_fragment_intake import PARENT, require, sha


TRACE="c74bd367e99b34008f1c89406196629251c6416ea60870d19be15837b2e956f3"


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gate=json.loads(args.gate.read_bytes())
    paths=(args.root,args.wide,args.transplant,args.companion)
    assert tuple(map(sha,paths))==(PARENT,WIDE,gate["transplant_sha256"],gate["companion_sha256"])
    require(sha(args.original)==ARCHIVE,"Unexpected physical technical-diagnostic archive")
    raw=archived(args.original,"policy-trace.npz",TRACE)
    with np.load(io.BytesIO(raw),allow_pickle=False) as witness:
        frames=witness["frames"]
        clocks=witness["native_tick"]
    gaps=np.flatnonzero(np.diff(clocks)!=4)+1
    require(gaps.tolist()==[890,891] and clocks[gaps].tolist()==[3572,3580],"Known original packet gap changed")
    root,wide,new,control=[torch.jit.load(str(path),map_location="cpu").eval() for path in paths]
    recs={}
    start,end=int(gaps[0])-10,int(gaps[-1])+5
    cameras=torch.from_numpy(frames[start:end]).float()/255
    native_cache=[runtime_cache(model) for model in (wide,new,control)]
    ref={}
    with torch.inference_mode():
        for j,t in enumerate(clocks[start:end]):
            now=cameras[j]
            known=[ref.get(t-lag,-1) for lag in LAGS]
            prior=known[0]
            live=torch.stack((now,torch.zeros_like(now) if prior<0 else (now-cameras[prior-start]).abs()))[None]
            values=[c.forward(start+j,int(t),now) for c in native_cache]
            want=root(live)
            left,moved,base=[v[0] for v in values]
            require(all(v[1:]==(known,prior) for v in values) and bit_equal(left[0],moved[0])
                    and all(bit_equal(a,b) for a,b in zip(moved[1:],base[1:],strict=True))
                    and all(bit_equal(a,b) for a,b in zip(base[:5],want,strict=True)),"Native gap altered paired equivalence")
            if start+j in gaps:
                skipped=torch.stack((now,(now-cameras[j-1]).abs()))[None]
                previous=root(skipped)
                recs[str(t)]=dict(previous_captured=int(clocks[start+j-1]),past_indices=known,exact_difference_index=prior,
                                  root_focus_probability_zero_diff=float(base[1].softmax(1)[0,1]),
                                  hypothetical_root_focus_probability_diff_across_gap=float(previous[1].softmax(1)[0,1]),
                                  wrong_cross_gap_difference_pixels=int(torch.count_nonzero(skipped[:,1])))
                require(prior==-1 and any(x>=0 for x in known[1:]),"Missing immediate frame and available older cache are both needed")
            ref[t]=start+j
    result=dict(seed=SEED,role="external technical witness only",source_archive_sha256=ARCHIVE,raw_camera_sha256=TRACE,
                offline_gate_sha256=sha(args.gate),code_sha256=sha(Path(__file__)),rows=end-start,real_gap_windows=recs,
                verified="same exact cache and bitwise designated outputs through both actual nonconsecutive camera packets",
                game_input=0,contributes_to_primary_history_count=False)
    write(args.output,result)
    print(json.dumps(result))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("gate","original","root","wide","transplant","companion","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    run(cli.parse_args())
