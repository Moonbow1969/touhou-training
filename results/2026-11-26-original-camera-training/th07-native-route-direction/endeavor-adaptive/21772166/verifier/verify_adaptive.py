"""Verify a TH07 route source from recorded actions, same-window RGB, and the native four-tick journal."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
from itertools import combinations
from pathlib import Path
import numpy as np
from route_contract import EXPECTED, load_contract
from stock_gate import validate
from phase_clock import FirstStableClock
from outcome_check import inspect_outcome,AMENDMENT

ORDER_SHA='d0d9344aeab8f7618a0112356c411c758564239a6af43984d277e951e08cdd12'

def require(ok,message):
    if not ok:
        raise ValueError(message)

def digest(data):
    return hashlib.sha256(data).hexdigest()

class Source:
    def __init__(self,path):
        self.path=path
        self.tar=None
        if path.is_file():
            self.tar=tarfile.open(path)
            self.members={m.name.removeprefix('./'):m for m in self.tar.getmembers() if m.isfile()}
    def read(self,name):
        if self.tar is None:
            return (self.path/name).read_bytes()
        return self.tar.extractfile(self.members[name]).read()
    def present(self,name):
        return (self.path/name).is_file() if self.tar is None else name in self.members
    def json(self,name):
        return json.loads(self.read(name))
    def camera(self,arm):
        rows=[json.loads(x) for x in self.read(arm+'/decisions.ndjson').splitlines()]
        raw=np.frombuffer(self.read(arm+'/cameras.bin'),np.uint8).reshape(-1,46272)
        obs=[q for q in rows if 'camera_sha256' in q]
        require(len(obs)==len(raw),'camera record count')
        for q,v in zip(obs,raw):
            require(q['camera_sha256']==digest(v[:13824]) and q['rgb_sha256']==digest(v[13824:46080]),'camera byte provenance')
        return rows,raw

def read_arm(source,arm,spec,pivot,prefix):
    rows,camera=source.camera(arm)
    t=pivot['tick'];end=rows[-1]['tick'];idx=np.arange(t,end+1)
    require(source.present(arm+'/complete'),'unsealed physical path')
    for k in ('tick','word','spares','bombs','camera_sha256','rgb_sha256','phase_pair','gui_pointer','message'):
        require(rows[0][k]==pivot[k],f'{arm} anchor {k}')
    with tarfile.open(fileobj=io.BytesIO(source.read(arm+'/raw.tgz'))) as archive:
        names={m.name.removeprefix('./'):m for m in archive.getmembers() if m.isfile()}
        def raw(n):return archive.extractfile(names[n]).read()
        stage=np.frombuffer(raw('phase-native.bin'),'<i4').reshape(-1,25)
        record=np.frombuffer(raw('practice-record-prefix.bin')[44:],'<u2').reshape(-1,2)
        meta=list(csv.DictReader(io.StringIO(raw('native-input.csv').decode())))
        require(meta and all([r['rank'],r['shot'],r['continues']]==['1','0','0'] for r in meta),'rank shot continue')
        require(raw('restored-original-gray.bin')==camera[0,:10752].tobytes() and raw('restored-original-rgb.bin')==camera[0,13824:46080].tobytes(),'restored anchor pixels')
    require(t<end<=t+160 and len(stage)>end and len(record)>end,'native endpoint extent')
    ok=(stage[idx,23]==1)&(stage[idx,24]==0)
    audit=inspect_outcome(source.read(arm+'/raw.tgz'),rows,arm in ('s0-free','s0-fixed-tape'))
    known_idx=idx[ok]
    require(np.array_equal(stage[known_idx,0],known_idx) and np.array_equal(stage[known_idx,1],known_idx),'conflicting native clocks')
    require(np.array_equal(stage[known_idx,2],record[known_idx,0]) and np.array_equal(stage[known_idx,3],record[known_idx-1,0]) and np.array_equal(stage[known_idx,4],record[known_idx,1]),'source word/event slot disagreement')
    choices=[r for r in rows if 'applied_mask' in r]
    require([r['tick'] for r in choices]==list(range(t,end,4)),'request clock coverage')
    prefix_choices=[r for r in prefix if 'applied_mask' in r]
    require([r['tick'] for r in prefix_choices]==list(range(4,t,4)),'prefix clock coverage')
    for r in prefix_choices+choices:
        used=record[r['tick']+1:min(end,r['tick']+4)+1,0]
        require(len(used)>0 and np.all(used==r['applied_mask']),f"raw consumption at {r['tick']}")
    if spec['kind']!='historical-fixture':
        require(all(r['sampling_seed']==spec['sampling_seed'] for r in choices),'fork RNG seed')
    require(not np.any(record[idx[1:],0]&2),'new Bomb in suffix')
    forced=[]
    if spec['kind']=='direction':
        for r in choices:
            if r['tick']>=t+16:break
            w=r['applied_mask'];d=(int(bool(w&32))-int(bool(w&16))+1)*3+(int(bool(w&128))-int(bool(w&64))+1)
            require(d==spec['direction'] and (w&48)!=48 and (w&192)!=192,'forced physical direction')
            forced.append(d)
    hits=idx[1:][(record[idx[1:],1]&2)!=0];first=int(hits[0]) if len(hits) else None
    horizon=rows[-1].get('endpoint')=='horizon' and end==t+160
    if first is None:
        require(horizon,'no verified first hit or complete horizon')
    else:
        require(end-first<=4 and rows[-1]['kind'] in (1,4),'contact endpoint delay')
    duration=(first if first is not None else end)-t
    preceding=stage[t:t+duration]
    protected=np.any(preceding[:,9]!=0) or np.any(preceding[:,11]!=0) or np.any(preceding[:,12]!=0)
    return dict(**audit,observed_end_tick=end,first_contact_tick=first,contact_or_right_censor_ticks=duration,horizon_censored=first is None,actions=len(choices),all_original_words_consumed=True,complete_four_tick_windows=(end-t)//4,partial_native_ticks=(end-t)%4,forced_directions=forced,protected_before_event=bool(protected),eligible_for_direction_comparison=bool(duration>4 and not protected and (len(forced)==4 if spec['kind']=='direction' else True)),end_stock=stage[end,5:10].tolist(),anchor_rgb_sha256=pivot['rgb_sha256']), (stage[idx,:23],record[idx],camera)

def inspect(source,expected_registration_sha256,reforward=None):
    s=Source(source);plan=s.json('registration.json');start=plan['tick'];seed=plan['seed']
    require(plan['parent_plan_sha256']==EXPECTED and plan['role']=='train','physical registration lineage')
    require(digest(s.read('registration.json'))==expected_registration_sha256,'unrecognized signed future enrollment')
    require(plan.get('selector_sha256')=='4762c72e276de9d0f9971097eb254d5b4746c885f2c68a0ee99b9900845099c6','selector code binding')
    require(plan.get('outcome_amendment_sha256')==AMENDMENT,'outcome amendment registration')
    selector=FirstStableClock(*plan['prospective_band'])
    require(plan['streams']==[2*seed,2*seed+1],'stream registration')
    require(set(plan['branch_order'])==set(plan['branches']) and len(plan['branch_order'])==21 and plan['branch_order'][0]=='s0-free' and plan['branch_order'][1]=='s0-fixed-tape' and seed==21772166 and plan.get('order_amendment_sha256')==ORDER_SHA,'roster')
    prefix,pixels=s.camera('prefix');p=prefix[-1]
    for row in prefix:
        result_of_clock=selector.observe(row)
        if result_of_clock in ('anchor','no-anchor','original-terminal'):break
    logged=[json.loads(l) for l in s.read('prefix/candidate-eligibility.ndjson').splitlines()] if s.present('prefix/candidate-eligibility.ndjson') else []
    require(selector.candidate_log==logged,'recorded candidate evidence differs from source')
    require((selector.selected_tick is not None)==s.present('pivot.json'),'actual snapshot differs from the first eligible original tick')
    start=selector.selected_tick
    result=dict(seed=seed,role='train',prospective_band=plan['prospective_band'],checked_candidate_count=len(logged),physical_prefix_observed=len(prefix),registration_sha256=digest(s.read('registration.json')),complete_anchor=False,qualified=False,branches={},issues={})
    if not s.present('pivot.json'):
        result['outcome_exact']=False;result['state_complete']=False;result['disposition']='no enrolled anchor';result['last_clock']=p['tick'];return result
    require(p==s.json('pivot.json') and p['tick']==start,'pivot readback')
    validate(p['phase_pair'],p)
    require(s.read('anchor-rgb.bin')==pixels[-1,13824:46080].tobytes() and s.read('prior-gray.bin')==pixels[-2,:10752].tobytes(),'anchor and previous pixels')
    result.update(complete_anchor=True,anchor_tick=start,anchor_rgb_sha256=p['rgb_sha256'])
    cache={};seeds={}
    replay=json.loads(Path(reforward).read_bytes()) if reforward else (s.json('policy-reforward.json') if s.present('policy-reforward.json') else {})
    for arm in plan['branch_order']:
        try:
            spec=load_contract(plan,arm);r,raw=read_arm(s,arm,spec,p,prefix)
            if arm in ('s0-free','s0-fixed-tape'):cache[arm]=raw
            st=s.read(arm+'/initial-rng.bin'); i=spec['stream']
            require(st==seeds.setdefault(i,st),'stream start differs')
            r['policy_replay']=replay.get(arm)
            result['branches'][arm]=r
        except (ValueError,KeyError,FileNotFoundError,IndexError,tarfile.TarError) as exc:
            result['issues'][arm]=str(exc)
    if len(seeds)==2:require(seeds[0]!=seeds[1],'same RNG for both streams')
    same=False
    if len(cache)==2:
        an,aw,ac=cache['s0-free'];bn,bw,bc=cache['s0-fixed-tape'];count=min(len(ac),len(bc))
        is_tape=s.json('s0-fixed-tape/fixed-tape-source.json')==dict(source='s0-free',sha256=digest(s.read('s0-free/decisions.ndjson')))
        same=bool(is_tape and np.array_equal(an,bn) and np.array_equal(aw,bw))
        result['duplicate']=dict(identical_numerical_native_trajectory=same,common_frames=count,rgb_identical=int(np.all(ac[:count,13824:46080]==bc[:count,13824:46080],axis=1).sum()),gray_identical=int(np.all(ac[:count,:10752]==bc[:count,:10752],axis=1).sum()),native_ticks_including_anchor=len(an))
    physical=bool(not result['issues'] and len(result['branches'])==21 and same)
    gaps=sum(len(q['passive_gaps']) for q in result['branches'].values())
    physical=physical and gaps<=2
    policy=bool(physical and all((r['policy_replay'] or {}).get('sampled_four_heads_reproduced')==r['actions']==(r['policy_replay'] or {}).get('issued_native_words_reproduced') for r in result['branches'].values()))
    result.update(exact_native_gate=physical,outcome_exact=policy,state_complete=bool(policy and not gaps),passive_gap_count=gaps,qualified=policy,whole_original_group=seed,direction_preferences=[])
    if policy:
        for a,b in combinations(range(9),2):
            pairs=[(result['branches'][f's{i}-d{a}'],result['branches'][f's{i}-d{b}']) for i in range(2)]
            if not all(x['eligible_for_direction_comparison'] and y['eligible_for_direction_comparison'] for x,y in pairs):continue
            signs=[np.sign(x['contact_or_right_censor_ticks']-y['contact_or_right_censor_ticks']) for x,y in pairs]
            if signs[0]!=0 and signs[0]==signs[1]: result['direction_preferences'].append([a,b] if signs[0]>0 else [b,a])
    return result

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('source',type=Path);cli.add_argument('output',type=Path);cli.add_argument('--reforward',type=Path);cli.add_argument('--registration-sha256',required=True);a=cli.parse_args()
    result=inspect(a.source,a.registration_sha256,a.reforward); data=json.dumps(result,indent=2)+'\n'
    a.output.write_text(data,encoding='utf8'); print(a.output,result['qualified'],len(result['branches']),result['issues'])
