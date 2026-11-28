import sys, csv, gzip, hashlib, struct, json
from pathlib import Path
import numpy as np
from PIL import Image
from enroll import S,OLD,W,sha,read
sys.path[:0]=['work/th14-rl/tools/rollout-worker-probe/th07-retail100b','work/th14-rl/replays']
from seal import source_info,direction

def save(p,v):
    q=p.with_suffix('.tmp'); q.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8'); q.replace(p)

def verify(seed):
    plan=read(S/'protocol.json'); case=S/str(seed); p=case/'physical'; orig=OLD/'raw'/f'{seed}-parent'
    row,=[r for r in plan['sources'] if r['seed']==seed]; reg=read(case/'registration.json'); custody=read(case/'source-custody.json')
    assert reg['roster_sha256']==sha(S/'protocol.json') and reg['preflight_amendment_sha256']==sha(S/'preflight-effective.json')
    assert reg['source_role']==row['role']=='train' and reg['seed']==seed
    assert custody['registration_sha256']==sha(case/'registration.json')
    for n,h in custody['members'].items():assert sha(p/n)==h,n
    assert sha(orig/'source-transfer.json')==row['source_transfer_sha256']
    for n,h in row['source_sha256'].items():assert sha(orig/n)==h,n
    assert (p/'replay/reader.exit').read_text().strip()=='0'
    assert {l.split()[1]:l.split()[0] for l in (p/'build.sha256').read_text().splitlines()}=={'th07.exe':plan['executable_sha256'],'th07.dat':plan['data_sha256']}
    words,_,_=source_info(orig/'official-policy.rpy',1)
    recorded=np.frombuffer((orig/'record-stage1.bin').read_bytes()[44:],'<u2').reshape(-1,2)[:,0]
    assert len(recorded)==reg['terminal']+1 and np.array_equal(recorded,words[:len(recorded)])
    lived=np.zeros(len(recorded),dtype=bool)
    clock=np.loadtxt(p/'clock.csv',dtype=np.int64,delimiter=','); tick,word,prev,marked,stage,gt,flags,cursor,base,mgr=clock.T
    assert tick[0]<=12 and abs(tick[-1]-reg['terminal'])<=24 and np.all(np.diff(tick)>0) and np.all(tick%4==0)
    assert np.all(stage==1) and np.all(flags==12) and np.all(mgr>0) and np.array_equal(gt,tick) and np.all(cursor-base==44+4*tick)
    assert np.array_equal(word,words[tick-1]) and np.array_equal(prev,words[tick-2])
    frames=np.frombuffer(gzip.decompress((p/'gray.raw.gz').read_bytes()),np.uint8).reshape(-1,112,96)
    timing=np.loadtxt(p/'timing.csv',delimiter=',',dtype=np.int64);cost=np.loadtxt(p/'writer-cost.csv',delimiter=',',dtype=np.int64)
    assert len(frames)==len(tick) and np.array_equal(timing[:,0],tick) and np.array_equal(cost[:,0],tick)
    witnesses=[]
    with gzip.open(p/'crop-witness.bgra.gz','rb') as f:
        while token:=f.read(4):
            t=struct.unpack('<I',token)[0];i=int(np.searchsorted(tick,t))
            assert tick[i]==t and marked[i]; raw=f.read(384*448*4)
            independent=Image.frombytes('RGB',(384,448),raw,'raw','BGRX').convert('L').resize((96,112),Image.Resampling.BOX)
            assert np.array_equal(frames[i],np.asarray(independent))
            witnesses.append(dict(index=i,tick=t,raw_sha256=hashlib.sha256(raw).hexdigest()))
    assert [z['index'] for z in witnesses]==np.flatnonzero(marked).tolist()
    coords=np.fromfile(p/'native.bin','<f4').reshape(-1,5,2);xy=coords[:,0];assert len(xy)==len(tick)
    loc_good=np.isfinite(coords).all(axis=(1,2))&np.all((xy>=0)&(xy<=[384,448]),axis=1)
    for i,j in ((1,2),(3,4)):loc_good&=np.max(np.abs((coords[:,i]+coords[:,j])/2-xy),axis=1)<.02
    stock=np.genfromtxt(p/'stock.csv',delimiter=',',names=True,dtype=None,encoding=None);assert np.array_equal(stock['tick'],tick)
    names=('score','lives','bombs','misses','bombs_used')
    with (orig/'native-input.csv').open() as f:
        states={}
        for r in csv.DictReader(f):
            if int(r['stage'])!=1 or int(r['rank'])!=1 or int(r['shot'])!=0 or int(r['continues'])!=0:continue
            key=int(r['tick'])
            if 0<key<len(recorded):
                assert int(r['word'])==int(r['record_slot'])==recorded[key]
                assert int(r['previous_word'])==int(r['previous_slot'])==recorded[key-1]
                lived[key]=int(r['retry'])==0
            states.setdefault(key,set()).add(tuple(float(r[n]) for n in names))
    def matches(i):
        observed=tuple(float(stock[n][i]) for n in ('score','lives','bombs','misses','spent'))
        return states.get(int(tick[i]),set())=={observed}
    match=np.fromiter((matches(i) for i in range(len(tick))),bool)
    stable=(stock['stable']==1)&(stock['rank']==1)&(stock['shot']==0)&(stock['continues']==0)&(stock['record']==word)&(stock['previous_record']==prev)
    good=stable&match&loc_good
    consecutive=np.lib.stride_tricks.sliding_window_view(np.diff(tick)==4,4).all(1)
    rows=np.flatnonzero(consecutive&np.lib.stride_tricks.sliding_window_view(good,5).all(1))+4
    rows=rows[tick[rows]+3<len(recorded)]
    rows=rows[lived[tick[rows,None]+np.arange(4)].all(1)];t=tick[rows];ch=words[t].astype(int)
    edge=np.diff(((words>>1)&1).astype(int),prepend=0)>0; offsets=t[:,None]+np.arange(4)
    actions=np.stack((direction(ch),(ch>>2)&1,ch&1,edge[offsets].any(axis=1)),axis=1).astype('u1')
    assert np.all(tick[rows-1]==t-4)
    np.savez_compressed(p/'training-labels.npz',decision_row=rows.astype('i4'),native_tick=t.astype('i4'),predecessor_row=(rows-1).astype('i4'),
        five_native_frame_rows=(rows[:,None]+np.arange(-4,1)).astype('i4'),xy_at_camera_native=xy[rows].astype('f4'),action=actions,
        stage_replay_words=words.astype('u2'),all_camera_native_ticks=tick.astype('i4'),original_future_words=words[offsets].astype('u2'),all_stock_and_score_match=match,all_camera_state_stable=stable)
    base=dict(source_id=seed,role='train',source_group='original-ai',author=f'AI-{seed}',physical_lane=reg['host'],
        native_ticks=[int(tick[0]),int(tick[-1])],camera_rows=len(tick),paired_training_rows=len(rows),low_file='gray.raw.gz',low_sha256=sha(p/'gray.raw.gz'),
        labels_file='training-labels.npz',labels_sha256=sha(p/'training-labels.npz'))
    wall=(timing[-1,1]-timing[0,1])*1e-9
    result=dict(**base,admitted=bool(len(rows)),protocol_sha256=sha(S/'protocol.json'),human_protocol_sha256=plan['human_protocol_sha256'],
        original_replay_sha256=row['source_sha256']['official-policy.rpy'],original_transfer_sha256=row['source_transfer_sha256'],physical_custody_sha256=sha(case/'source-custody.json'),
        exact_original_play_mode_words=len(recorded),original_label_slots_verified=4*len(rows),exact_replay_words=len(tick),exact_previous_replay_words=len(tick),observed_stable_state=int(stable.sum()),exact_score_and_stock=int((stable&match).sum()),valid_xy=int(loc_good.sum()),reference_crops=witnesses,
        first_stock=[float(stock['lives'][0]),float(stock['bombs'][0])],last_observed_stock=[float(stock['lives'][-1]),float(stock['bombs'][-1])],
        smooth_four_tick_intervals=int(np.sum(np.diff(tick)==4)),observed_stage_tick_rate=float((tick[-1]-tick[0])/wall),original_replay_seconds=float(wall))
    save(p/'source-audit.json',result)
    return dict(**base,native_path=f'{seed}/physical',source_audit_sha256=sha(p/'source-audit.json'))
if __name__=='__main__':
    for s in sys.argv[1:]:print(verify(int(s)),flush=True)
