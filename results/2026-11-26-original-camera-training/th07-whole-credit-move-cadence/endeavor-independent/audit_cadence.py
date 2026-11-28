"""Repeat the original four Torch draws, then audit each cadence commitment against actual frozen input."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

def sha(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def verify(folder,model):
    plan=json.loads((folder/'finished-game.json').read_bytes())
    checked=json.loads((folder/'verified.json').read_bytes())
    root_hash='a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e'
    assert plan['sha256']==root_hash==sha(model)
    torch.set_num_threads(1)
    actor=torch.jit.load(str(model),map_location='cpu').eval()
    rng=torch.Generator().manual_seed(plan['seed'])
    with np.load(folder/'policy-trace.npz',allow_pickle=False) as z:
        f=z['frames'];ticks=z['native_tick'];acts=z['action'];draw=z['sampled_action'];logs=z['logp'];values=z['value'];times=z['camera_ns']
    assert len(f)==len(ticks)==len(acts)==len(draw)==len(times)
    prev=None;prevbucket=None;commit=None
    logerr=0.;valueerr=0.;draw_count=0;diff_commit=0;max_drift=0
    applied=list(csv.DictReader((folder/'applied.csv').open()))
    assert len(applied)==len(draw)
    with torch.inference_mode():
        for i,(frame,t) in enumerate(zip(f,ticks)):
            cur=torch.from_numpy(frame).float()/255
            heads=actor(torch.stack((cur,torch.zeros_like(cur) if prev is None else (cur-prev).abs()))[None])
            generated=[int(torch.multinomial(h.softmax(-1),1,generator=rng)) for h in heads[:4]]
            assert np.array_equal(draw[i],generated),f'Torch RNG mismatch at original action {i}'
            score=np.array([float(h.log_softmax(-1)[0,y]) for h,y in zip(heads[:4],generated)])
            logerr=max(logerr,float(np.abs(score-logs[i]).max()))
            valueerr=max(valueerr,abs(float(heads[4].item())-values[i]))
            bucket=(int(t)-4)//plan['move_hold_ticks']
            if prevbucket!=bucket:commit=generated[0];prevbucket=bucket
            diff_commit+=int(commit!=generated[0])
            expected=[commit,*generated[1:]];assert np.array_equal(acts[i],expected)
            move,focus,shoot,bomb=expected
            word=(16,0,32)[move//3]|(64,0,128)[move%3]|4*focus|shoot|2*bomb
            a=applied[i]
            assert int(a['camera_tick'])==int(a['applied_tick'])==int(a['frozen_tick'])==t and word==int(a['requested_word'])
            max_drift=max(max_drift,(int(a['apply_ns'])-int(times[i]))/1e6)
            draw_count+=4;prev=cur
    assert logerr<1e-5 and valueerr<1e-5
    return dict(seed=plan['seed'],role=plan['role'],arm=plan['arm'],rank=plan['native_rank'],actor_sha256=root_hash,case_policy_trace_sha256=sha(folder/'policy-trace.npz'),verified_original_sha256=sha(folder/'verified.json'),source_replay_sha256=sha(folder/'official-policy.rpy'),
                decisions=len(f),four_head_draws=draw_count,discarded_move_draws_with_different_direction=diff_commit,other_head_draws_and_controls_exact=True,all_committed_words_match_applied=True,
                max_absolute_sampled_logp_error=logerr,max_absolute_value_error=valueerr,max_camera_packet_to_ack_ms=max_drift,max_freeze_to_x_ms=checked['max_freeze_to_x_ms'],max_original_poll_ms=checked['max_synchronous_observer_ms'],
                original_full_windows=checked['complete_windows'],strict_full_windows=checked['strict_exact'],skipped=checked['skipped_decisions'],stale=len(checked['stale']),physical_end=plan['outcome'],last_native_tick=plan['terminal_observed_tick'],continues=checked['terminal_continues'],source_native_qualifier=checked['passed'],native_terminal_stock=checked['terminal_stock'],stage2=checked['stage2'],actual_bombs=checked['actual_bombs'],stage1_deaths=checked['stage1_deaths'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('model',type=Path);a=p.parse_args()
    print(json.dumps(verify(a.folder,a.model)))
