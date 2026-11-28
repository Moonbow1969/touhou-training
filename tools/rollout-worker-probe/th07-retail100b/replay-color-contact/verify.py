"""Bind one replay's genuine displayed RGB crops to independently captured native TRAIN contacts."""
import argparse,csv,hashlib,io,json,struct,tarfile,zlib
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

def h(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_bytes())
def save(p,o):p.write_text(json.dumps(o,sort_keys=True,indent=2)+'\n','utf8')
def rows(b):return list(csv.DictReader(io.StringIO(b.decode())))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def fields(r,names):return tuple(float(r[k]) for k in names)
def table(r,names):
    temp=defaultdict(set)
    for v in r:temp[int(v['tick'])].add(fields(v,names))
    return {t:next(iter(s)) for t,s in temp.items() if len(s)==1}
def gray(a):
    b=a.astype('uint32');return ((19595*b[:,:,0]+38470*b[:,:,1]+7471*b[:,:,2]+32768)>>16).astype('u1')
def low(a):
    b=a.reshape(112,4,96,4).astype('uint32')
    return ((((b.sum(3)+2)//4).sum(1)+2)//4).astype('u1')

def verify(study, original=None):
    reg=load(study/'registration.json');cust=load(study/'source-custody.json')
    require(cust['registration_sha256']==h((study/'registration.json').read_bytes()) and cust['source_sha256']==h((study/'source.tar.gz').read_bytes()),'actual playback custody')
    files={}
    with tarfile.open(study/'source.tar.gz','r|gz') as z:
        for m in z:
            if m.isfile():files[m.name]=z.extractfile(m).read()
    require({n:h(b) for n,b in files.items()}==cust['members'],'playback SHA')
    if original is None:
        original=study.parent/reg.get('original_study','th07-ordinary-contact-train')/'raw'/f"{reg['seed']}-parent"
    for n,k in [('official-policy.rpy','replay_sha256'),('record-stage1.bin','stage1_record_sha256'),('verified.json','native_original_receipt_sha256'),('contact-observer/original-contact.csv','original_contact_sha256')]:
        require(h((original/n).read_bytes())==reg[k],'ordinary source '+n)
    obs=rows(files['replay/native-state.csv']);orig=rows((original/'contact-observer/original-contact.csv').read_bytes())
    raw=list(struct.iter_unpack('<HH',(original/'record-stage1.bin').read_bytes()[44:]))
    cur=('word','previous','slot_event');state=('x','y','state','respawn_countdown','lives','bombs','misses','border','bomb_active')
    def matched(rows,shift):
        return [r for r in rows if 0<int(r['tick'])-shift<len(raw) and fields(r,cur)==(raw[int(r['tick'])-shift][0],raw[int(r['tick'])-shift-1][0],raw[int(r['tick'])-shift][1])]
    original_rows=matched(orig,0);replay_rows=matched(obs,1)
    states,inputs=table(original_rows,state),table(original_rows,cur)
    replay_state,replay_keys=table(replay_rows,state),table(replay_rows,cur)
    calibration={}
    for tag,a,b in [('keys',replay_keys,inputs),('state',replay_state,states)]:
        details={}
        for lag in [0,1]:
            trials=[t for t in range(64,1025) if t in a and t-lag in b]
            details[str(lag)]={'exact':sum(a[t]==b[t-lag] for t in trials),'n':len(trials)}
        calibration[tag]=details
    idx_state,idx_key=calibration['state']['0'],calibration['keys']['1']
    calibrated=(idx_state['exact']==idx_state['n']>=900 and idx_key['exact']==idx_key['n']>=900 and calibration['state']['1']['exact']<calibration['state']['1']['n'] and calibration['keys']['0']['exact']<calibration['keys']['0']['n'])
    fullrange=range(64, min(max(replay_state),max(states))+1)
    full={k:{'exact':sum(a[t]==b[t-s] for t in fullrange if t in a and t-s in b),'n':sum(t in a and t-s in b for t in fullrange)} for k,a,b,s in [('states',replay_state,states,0),('inputs',replay_keys,inputs,1)]}
    centers=[(t,'contact') for t in reg['original_contact_ticks']]+[(t,'control') for t in reg['control_centers']]
    payload=files['replay/rgb.z'];index={int(r['index']):r for r in rows(files['replay/camera-index.csv'])}
    gates=rows(files['replay/camera-gates.csv']);stable={};images={};verified=[];bad=Counter()
    for r in gates:
        if not int(r['post_same']):continue
        t=int(r['tick']);i=int(r['index']);s=index[i];start=int(s['offset']);size=int(s['bytes']);b=zlib.decompress(payload[start:start+size])
        require(len(b)==384*448*3 and t not in stable and int(r['pre_start'])<=int(r['pre_end'])<=int(r['camera_start'])<=int(r['camera_end'])<=int(r['post_end']),'physical capture')
        stable[t]=r
        reason=None
        if not calibrated:reason='input_or_state_lag_calibration_failed'
        elif t not in states or t not in replay_state:reason='missing_unique_native_state'
        elif states[t]!=replay_state[t]:reason='native_pose_stock_or_state_mismatch'
        elif t not in replay_keys or t-1 not in inputs or replay_keys[t]!=inputs[t-1]:reason='consumed_word_alignment_unknown'
        elif fields(r,('x','y','state','lives','bombs'))!=tuple(states[t][j] for j in [0,1,2,4,5]):reason='camera_native_association'
        row=dict(tick=t,file='replay/rgb.z',offset=start,length=size,sha256=h(b),index=i,physical_capture_ns=[int(r['camera_start']),int(r['camera_end'])],valid=not reason,reason=reason)
        verified.append(row)
        if reason:bad[reason]+=1
        else:images[t]=np.frombuffer(b,'u1').reshape(448,384,3)
    save(study/'frame-index.json',verified)
    effects=[];endpoints=[];cards=[]
    def native_t(t):
        if t not in states or t not in replay_state or states[t]!=replay_state[t]:return None
        s=states[t];return dict(x=s[0],y=s[1],state=int(s[2]),countdown=int(s[3]),spares=s[4],bombs=s[5],misses=s[6])
    for center,kind in sorted(centers):
        source_action_t=raw[center]
        prev,at=native_t(center-1),native_t(center);later=native_t(center+15)
        center_status=(prev is not None and at is not None and later is not None and (kind!='contact' or (prev['state']==0 and at['state']==2 and (source_action_t[1]&2) and later['misses']==at['misses']+1 and (raw[center+15][1]&4))))
        ts=list(range(center-24,center+25));ok=[t for t in ts if t in images]
        end=dict(center=center,kind=kind,original_and_replay_center_verified=bool(center_status),before=prev,at=at,plus15=later,official_record_flag=source_action_t[1],expected_frames=len(ts),independently_eligible_rgb=len(ok),missing_or_unqualified=[t for t in ts if t not in images])
        endpoints.append(end)
        # Simple TRAIN-only descriptive ablation. Original near-player 64x64 from privileged native XY;
        # all values are mean absolute changes per pixel per native tick on a fixed spatial patch.
        for mode,step in [('RGB_native_60',1),('gray_native_60',1),('gray_quarter_60',1),('gray_quarter_15',4)]:
            values=[]
            for t in range(center-24,center):
                if t not in images or t-step not in images or (step==4 and t%4!=0) or not center_status:continue
                a,b=images[t],images[t-step];x0,y0=states[t][:2]
                x=int(np.clip(round(x0)-32,0,320));y=int(np.clip(round(y0)-32,0,384))
                if mode!='RGB_native_60':
                    a,b=gray(a),gray(b)
                    if 'quarter' in mode:a,b=low(a),low(b);x//=4;y//=4
                side=16 if 'quarter' in mode else 64
                delta=np.abs(a[y:y+side,x:x+side].astype('int16')-b[y:y+side,x:x+side].astype('int16')).mean()/step
                values.append(float(delta))
            effects.append(dict(center=center,kind=kind,representation=mode,precontact_frames=len(values),mean_abs_near_player_change_per_tick=float(np.mean(values)) if values else None))
        cards.append((center,kind,[Image.fromarray(images[t]).resize((144,168)) if t in images else None for t in [center-24,center-12,center,center+12,center+24]]))
    poster=Image.new('RGB',(5*144+86,len(cards)*187+24),'white');draw=ImageDraw.Draw(poster)
    for j,l in enumerate([-24,-12,0,12,24]):draw.text((95+j*144,5),f'native tick {l:+d}',fill='black')
    for i,(center,k,pics) in enumerate(cards):
        draw.text((4,55+187*i),f'{k}\nt{center}',fill='black')
        for j,pic in enumerate(pics):
            if pic:poster.paste(pic,(86+j*144,23+i*187))
    poster.save(study/'original-replay-contact-windows.jpg',quality=91)
    deltas=np.diff([int(r['pre_start']) for r in gates if int(r['post_same'])]);shot_ms=[(int(r['camera_end'])-int(r['camera_start']))/1e6 for r in gates if int(r['post_same'])]
    first,last=obs[0],obs[-1]
    seconds=(int(last['start_ns'])-int(first['start_ns']))/1e9
    adjacent=[(a,b) for a,b in zip(verified,verified[1:]) if b['tick']==a['tick']+1]
    intervals=[(b['physical_capture_ns'][0]-a['physical_capture_ns'][0])/1e6 for a,b in adjacent]
    timing=dict(first_tick=int(first['tick']),last_tick=int(last['tick']),native_wall_seconds=seconds,native_ticks_per_second=(int(last['tick'])-int(first['tick']))/seconds,
                distinct_rgb_sha256=len({r['sha256'] for r in verified}),adjacent_tick_pairs=len(adjacent),identical_adjacent_rgb=sum(a['sha256']==b['sha256'] for a,b in adjacent),
                within_window_interval_ms_p50_p99=np.quantile(intervals,[.5,.99]).tolist(),all_gate_attempts=len(gates),unmatched_gate_attempts=sum(not int(r['post_same']) for r in gates))
    report=dict(source_seed=reg['seed'],source_role='train',measurement_role='engineering',game_build_sha256=reg['exe_sha256'],official_replay_sha256=reg['replay_sha256'],calibrated=calibrated,calibration_ticks=[64,1024],unique_original_alignment=calibration,whole_playback_comparison=full,timing=timing,
        reader_exit=int(files['replay/reader.exit']),accepted_physical_rgb_frames=len(stable),eligible_rgb_frames=len(images),excluded_reasons=bad,total_expected_inside_scientific_windows=49*6,eligible_inside_scientific_windows=sum(r['independently_eligible_rgb'] for r in endpoints),windows=endpoints,
        camera_shape=[448,384,3],compressed_rgb_bytes=len(payload),read_duration_ms_median_p99=np.quantile(shot_ms,[.5,.99]).tolist() if shot_ms else None,descriptive_ablation=effects,frame_index_sha256=h((study/'frame-index.json').read_bytes()),source_archive_sha256=cust['source_sha256'],scope='One previously enrolled original, three physical contacts and three fixed controls; descriptive motion only, no fitted model. A screen read is bracketed by the native replay clock and independently compared native pose; internal simulation or presentation timestamps are not implied.')
    save(study/'verified.json',report)
    print(json.dumps(dict(calibrated=calibrated,whole=full,eligible=report['eligible_inside_scientific_windows'],centers=[(r['center'],r['original_and_replay_center_verified'],r['independently_eligible_rgb']) for r in endpoints],bad=bad)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('--original',type=Path);args=p.parse_args();verify(args.study,args.original)
