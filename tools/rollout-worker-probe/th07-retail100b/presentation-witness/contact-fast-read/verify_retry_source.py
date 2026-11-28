"""Verify an actual once-retried read of the same X display write against original native controls."""
import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
import csv,hashlib,io,json,struct,tarfile,zlib
from pathlib import Path
import numpy as np

REC=struct.Struct("<16I3Q4I2Q")
META=struct.Struct("<16I3Q")
TARGETS=("before_inference_ns","action_send_monotonic_ns")


def require(ok,msg):
    if not ok:raise ValueError(msg)


def digest(data):return hashlib.sha256(data).hexdigest()
def load(p):return json.loads(p.read_bytes())
def nums(data):return [{k:int(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(data.decode()))]
def save(path,v):path.write_text(json.dumps(v,indent=2,sort_keys=True)+"\n","utf-8")


def audit_old(study,out):
    p=study/'raw/21770612-parent'
    source=p/'display-source.tar.gz'
    require(digest(source.read_bytes())==load(p/'display-custody.json')['display_source_sha256'],"previous source")
    denied={r['tick']-1 for r in load(out/'per-window.json') if r['mode']=='read_age1' and r['deadline']==TARGETS[0] and r['status']!='paired'}
    frames=[]
    with tarfile.open(source,'r|gz') as z:
        for m in z:
            if m.isfile() and m.name.endswith('.bin'):
                d=z.extractfile(m).read();frames.append(META.unpack_from(d))
    rawnums=[]
    for t in sorted(denied):
        subset=sorted([m for m in frames if m[4]<=t+1 and m[9]>=t-1])
        spans=[m for m in subset if m[4]!=m[9] and m[4]<=t<=m[9]]
        rawnums.append(dict(missing_read_tick=t,legacy_t=t+1,reason="no_stable_read_at_commit" if spans else "stable_reads_skip_target",before_or_after_invalid=any(not m[8] or not m[13] for m in subset),evidence=[dict(ordinal=m[0],before=m[4],after=m[9],both_valid=bool(m[8] and m[13]),read_ms=round((m[17]-m[16])/1e6,3)) for m in subset]))
    save(out,dict(source_sha256=digest(source.read_bytes()),missing=len(denied),late_only=0,causes=Counter(r["reason"] for r in rawnums),periodic_t_mod120_51=sum(t%120==51 for t in denied),rows=rawnums))


def score(study,seed,out):
    plan=load(study/"protocol.json")
    lane,=[r for r in plan["lanes"] if r["seed"]==seed];p=study/"raw"/f"{lane['seed']}-parent"
    transfer=load(p/'source-transfer.json')
    require(transfer['protocol_sha256']==digest((study/'protocol.json').read_bytes()),'protocol')
    for n,h in transfer['member_sha256'].items():require(digest((p/n).read_bytes())==h,n)
    custody=load(p/'display-custody.json');raw=p/'display-source.tar.gz'
    require(digest(raw.read_bytes())==custody['display_source_sha256'],'tar')
    display={}
    with tarfile.open(raw,'r|gz') as z:
        for m in z:
            if m.isfile():display[m.name.removeprefix('./')]=z.extractfile(m).read()
    require({n:digest(b) for n,b in display.items()}==custody['members'],'display custody')
    d=display['ordinary-action-deadlines.json']
    require(digest(d)==load(p/'disposition.json')['shadow_deadlines_sha256'],'deadlines')
    dd=json.loads(d);cmd={c['native_tick']:c for c in dd['commands']}
    original=nums((p/'native-input.csv').read_bytes());native={}
    for r in original:
        if r['stage']==1 and r['tick']==r['stageclock'] and not r['retry'] and (r['word'],r['previous_word'])==(r['record_slot'],r['previous_slot']):
            k=r['tick'];pair=(r['word'],r['previous_word']);require(native.setdefault(k,pair)==pair,'native words')
    applied={r['camera_tick']:r for r in nums((p/'applied.csv').read_bytes())}
    with np.load(p/'policy-trace.npz') as trace:
        frames={int(t):(i,int(ns),digest(g.tobytes())) for i,(t,ns,g) in enumerate(zip(trace['native_tick'],trace['camera_ns'],trace['frames'],strict=True))}
    bind,=nums(display['drawable-binding.csv']);wire={};j=-1
    events=nums(display['traffic.csv']);brackets=nums(display['native-brackets.csv'])
    # Single-thread producer. The subsequent wire-dispatch or native read starts after receipt fflush.
    upper_times=sorted(set([r['recv_ns'] for r in events]+[r['begin_ns'] for r in brackets]))
    for v in events:
        if (v['kind'],v['window'],v['client'],v['source_segment_or_serial'])==(2,bind['child'],bind['client'],bind['segment']) and v['width']==640 and v['height'] in (480,512):
            if v['client_seq']==bind['first_request']:j=0
            elif j>=0:j+=1
            rs=v['client_seq']
        if j>=0 and (v['kind'],v['window'],v['client'],v['width'],v['height'])==(1,bind['target'],bind['reader_client'],640,464):wire[(j,v['client_seq'])]=rs
    payload=display['frames.z'];primary={};eligible=defaultdict(list);allmeta=[];counts=Counter()
    for m in REC.iter_unpack(display['display-receipts.bin']):
        j=m[0];retry,same,wirefail,size=m[19:23];offset,stamp=m[23:]
        counts['physical_second_reads' if retry else 'physical_first_reads']+=1
        one,two=m[4:9],m[9:14]
        if wirefail:counts['failed_wire']+=1;continue
        require(wire.get((j,m[3]))==m[2] and m[16]<=m[17]<=m[18]<=stamp,'actual X order')
        data=None
        if size:
            data=zlib.decompress(payload[offset:offset+size]);require(len(data)==13824,'actual payload')
        if not retry:
            primary[j]=data
        elif primary.get(j) is None or data!=primary[j] or not same:
            counts['retry_image_or_primary_unconfirmed']+=1;continue
        if not(one[4] and two[4] and one[1]==two[1]==1 and one[0]==two[0]):continue
        if any(native.get(s[0])!=(s[2],s[3]) for s in (one,two)):continue
        if one[0]%4!=3 or data is None:continue
        pos=bisect_right(upper_times,stamp)
        upper=upper_times[pos] if pos<len(upper_times) else 2**63-1
        eligible[one[0]+1].append((retry,j,digest(data[:10752]),stamp,upper,m[17]))
        counts['stable_age1_repeat' if retry else 'stable_age1_primary']+=1
    result=[];summary={}
    for bound_index,bound in ((3,'payload_ready'),(4,'confirmed_receipt_upper_bound')):
        for deadline in TARGETS:
            for mode in ('original_single_read','single_plus_verified_reread'):
                label=f'{bound}/{deadline}/{mode}';hist=Counter();leads=[];lags=[]
                for t in range(132,max(cmd)+1,4):
                    if t not in cmd:hist['missing_original_decision']+=1;continue
                    c=cmd[t];i,ns,gray=frames[t];a=applied[t]
                    require(i==c['packet_seq']==a['sequence'] and ns<=c[TARGETS[0]]<=c[TARGETS[1]]<=a['apply_ns'] and c['old_gray_sha256']==gray and native[t][0]==c['current_word'] and c['requested_mask']==a['requested_word'],'original forward')
                    choices=[s for s in eligible[t] if not s[0] or mode=='single_plus_verified_reread']
                    timely=[s for s in choices if s[bound_index]<=c[deadline]]
                    if timely:
                        s=max(timely,key=lambda z:z[bound_index]);kind='paired';hist['gray_different']+=s[2]!=gray
                        leads.append((c[deadline]-s[bound_index])/1e6);lags.append((c[deadline]-s[5])/1e6)
                        result.append(dict(analysis=label,tick=t,ordinal=s[1],reread=bool(s[0]),status=kind,gray_equal=s[2]==gray,lead_ms=leads[-1],capture_to_deadline_ms=lags[-1]))
                    else:
                        kind=('metadata_completion_interval_crosses_deadline' if bound_index==4 and any(s[3]<=c[deadline] for s in choices) else 'payload_late') if choices else 'no_stable_verified_age1'
                        result.append(dict(analysis=label,tick=t,status=kind))
                    hist[kind]+=1
                summary[label]=dict(hist,lead_ms_p10_p50_p90=np.round(np.quantile(leads,[.1,.5,.9]),3).tolist() if leads else [],capture_to_deadline_ms_p10_p50_p90=np.round(np.quantile(lags,[.1,.5,.9]),3).tolist() if lags else [])
    ver=load(p/'verified.json') if (p/'verified.json').is_file() else {};term=original[-1]
    save(out/'per-window.json',result)
    save(out/'continuous-result.json',dict(seed=lane['seed'],role=lane['role'],physical_status=load(p/'disposition.json')['status'],whole_credit={k:ver.get(k) for k in ('actions','outcome','terminal_observed_tick','wall_seconds')},first_native=original[0],last_native=term,stage2=any(v['stage']==2 for v in original),continues=max(v['continues'] for v in original),
      scheduled_ticks=[132,max(cmd)],recorded_decisions=len(cmd),physical_display=counts,summary=summary,probe_exit=dd['probe_exit'],raw_bytes=custody['combined_raw_bytes'],compressed_frame_bytes=len(payload),package_sha256=custody['display_source_sha256'],per_window_sha256=digest((out/'per-window.json').read_bytes()),
      timing="Read age uses native memory observed on both sides of each physical XGetImage. The materialized image and X certificate use distinct availability clocks. Subsequent same-thread native-read start or wire-event dispatch strictly bounds metadata fflush above. Internal simulation/render submission tick not measured."))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('study',type=Path);ap.add_argument('--previous',type=Path);args=ap.parse_args()
    if args.previous:audit_old(args.previous,args.study/'prior-unavailable.json')
    score(args.study)
