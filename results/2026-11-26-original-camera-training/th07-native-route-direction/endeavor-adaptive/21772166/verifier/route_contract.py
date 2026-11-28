"""Preregister one balanced 2-stream direction branch roster for an allocated cold original."""
import hashlib,json,random
from pathlib import Path
EXPECTED='4ff72f6a9ab5b1f7ae6d2dd2ebdb066a751d6fdb8371b26ba30a71c316e0e1fc'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def roster(plan_file,seed):
    assert sha(plan_file)==EXPECTED
    plan=json.loads(Path(plan_file).read_bytes());row,=[r for r in plan['anchors'] if r['credit_id']==seed]
    streams=[seed*2,seed*2+1]
    branches={}
    for i,rng in enumerate(streams):
        branches[f's{i}-free']=dict(stream=i,sampling_seed=rng,kind='free',direction=None)
        for direction in range(9):branches[f's{i}-d{direction}']=dict(stream=i,sampling_seed=rng,kind='direction',direction=direction)
    duplicate='s0-fixed-tape';branches[duplicate]=dict(stream=0,sampling_seed=streams[0],kind='fixed',direction=None,fixed_source='s0-free')
    order=[k for k in branches if k not in ('s0-free',duplicate)];random.Random(seed).shuffle(order)
    return dict(**row,seed=seed,controller_seed=seed,role='train',parent_plan_sha256=EXPECTED,pure_visual_parent_sha256=plan['parent_sha256'],
                opening=plan['retail_game'],anchor_ticks=[row['tick']],intervention_ticks=16,horizon_ticks=160,streams=streams,branches=branches,
                branch_order=['s0-free',*order,duplicate],directions={k:v['direction'] for k,v in branches.items() if v['kind']=='direction'},
                training_observation='Only the original anchor planar uint8 RGB(3,112,96) is eligible. Branch renders, clocks, stock, phase and XY are for verification and outcome labels only.')
def load_contract(plan,arm):
    if arm=='prefix':return None
    spec=plan['branches'][arm];stream=spec['stream'];assert stream in (0,1) and spec['sampling_seed']==plan['seed']*2+stream
    if spec['kind']=='direction':assert spec['direction'] in range(9) and arm==f's{stream}-d{spec["direction"]}'
    elif spec['kind']=='fixed':assert spec['fixed_source']=='s0-free' and stream==0
    else:assert spec['kind']=='free' and arm==f's{stream}-free'
    return spec
