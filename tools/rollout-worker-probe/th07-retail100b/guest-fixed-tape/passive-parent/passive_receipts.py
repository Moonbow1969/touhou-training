"""Transport and verify evidence only. Never supply gameplay inputs to a policy."""
import csv, hashlib, json, math, os, struct, sys
from pathlib import Path

PACKET=struct.Struct('<6IQ');HEADER=struct.Struct('<4I');STATE=struct.Struct('<15I15f');TIMES=struct.Struct('<4I5Q');REJECT=0x10000000
NAMES='valid tick stage stageclock rank continues word previous record previous_record manager pointer block flags retry lives bombs misses bombs_used power'.split()
sha=lambda b:hashlib.sha256(b).hexdigest()

def reject_packet(relay,output,row,payload,expected,reason):
    # Ask the live recorder to seal while the last pre-action camera is still current.
    # Preserve host bytes even if the offline evidence channel has already failed.
    delivered=False
    try:
        relay.stdin.write(struct.pack('<I',REJECT));relay.stdin.flush();delivered=True
    except (OSError,ValueError):pass
    header=PACKET.pack(*(row[k] for k in ('kind','index','tick','word','spares','bombs','camera_ns')))
    raw=header+payload
    with (output/'rejected-packet.bin').open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    body=dict(reason=reason,expected=expected,received=row,packet_sha256=sha(raw),rejection_signal_sent=delivered)
    with (output/'rejected-packet.json').open('x') as f:json.dump(body,f,indent=2);f.write('\n')
    raise ValueError(reason)

def read_rows(file):
    buf=file.read_bytes();magic,width,count,rejected=HEADER.unpack_from(buf)
    assert magic==0x31575054 and width==424 and 0<count<=2048 and rejected in (0,1)
    assert len(buf)==HEADER.size+width*count
    rows=[]
    for i in range(count):
        p=HEADER.size+i*width;v=TIMES.unpack_from(buf,p);p+=TIMES.size
        s=[]
        for j in range(2):
            values=STATE.unpack_from(buf,p);p+=STATE.size
            values=tuple(None if isinstance(x,float) and not math.isfinite(x) else x for x in values)
            one=dict(zip(NAMES,values[:20],strict=True));one['xy_and_corners']=[list(values[k:k+2]) for k in range(20,30,2)]
            s.append(one)
        first_raw,second_raw,first_policy,second_policy=[buf[p+32*j:p+32*(j+1)].hex() for j in range(4)]
        assert v[0]==i and v[4]<=v[5]<=v[6]<=v[7]<=v[8]
        def admitted(n):return n['valid']==7 and n['tick']==v[2] and n['stageclock']==v[2] and n['record']==n['word'] and n['previous_record']==n['previous']
        rows.append(dict(seq=v[0],kind=v[1],tick=v[2],first_ns=v[5],before=s[0],after=s[1],second_read_bracket_ns=[v[6],v[7]],total_ns=v[8]-v[4],
                         full_frame_sha256=[first_raw,second_raw],policy_camera_sha256=[first_policy,second_policy],
                         valid_native_pair=all(admitted(n) for n in s),same_native_fields=s[0]==s[1],second_image_valid=v[3]==1,
                         live_rng=None,live_rng_reason='no verified per-decision RNG sensor for this build'))
    return bool(rejected),rows

def verify_case(folder):
    from record_proof import verify_archive
    native=folder/'native';rejected,w=read_rows(native/'passive-witness.bin');journal=verify_archive(native)
    with (native/'applied.csv').open() as f:applied=list(csv.DictReader(f))
    with (native/'native-input.csv').open() as f:live=list(csv.DictReader(f))
    packets=[json.loads(line) for line in (folder/'received-headers.ndjson').read_text().splitlines()]
    lookup={row['seq']:row for row in w}
    for packet in packets:
        if packet['kind'] not in (1,4):continue
        row=lookup[packet['index']]
        assert packet['tick']==row['tick'] and packet['camera_ns']==row['first_ns'] and packet['camera_sha256']==row['policy_camera_sha256'][0]
    distinct=[r['seq'] for r in w if r['second_image_valid'] and r['valid_native_pair'] and r['same_native_fields'] and r['policy_camera_sha256'][0]!=r['policy_camera_sha256'][1]]
    result=dict(rejected=rejected,journal=journal,samples=len(w),admitted_native_pairs=sum(x['valid_native_pair'] for x in w),
                missing_secondary=sum(not x['second_image_valid'] for x in w),observed_stable_native_different_camera=distinct,
                maximum_observer_ms=max(r['total_ns'] for r in w)/1e6,physical_claim='diagnostic evidence only')
    if rejected:
        body=json.loads((folder/'rejected-packet.json').read_bytes());raw=(folder/'rejected-packet.bin').read_bytes();last=packets[-1];r=w[-1]
        vals=PACKET.unpack_from(raw);assert len(raw)==PACKET.size+13824 and sha(raw)==body['packet_sha256'] and sha(raw[32:])==r['policy_camera_sha256'][0]
        assert all(body['received'][k]==v for k,v in last.items() if k!='receipt_origin') and vals==tuple(last[k] for k in ('kind','index','tick','word','spares','bombs','camera_ns')) and r['seq']==last['index']
        assert len(applied)==last['index'] and all(int(a['sequence'])==i and int(a['camera_tick'])<r['tick'] for i,a in enumerate(applied))
        dump=(native/'practice-record-prefix.bin').read_bytes();assert len(dump)==44+4*(r['tick']+1)
        actual=[a for a in live if int(a['tick'])==r['tick'] and int(a['flags'])&4]
        assert actual and all((int(a['record_slot'])&247)==(vals[3]&247) for a in actual)
        assert struct.unpack_from('<H',dump,44+4*r['tick'])[0]&247==vals[3]&247
        slots={}
        for line in live:
            if not int(line['flags'])&4 or int(line['stage'])!=1:continue
            tick=int(line['tick'])
            for t,word in ((tick,line['record_slot']),(tick-1,line['previous_slot'])):
                masked=int(word)&247
                if t>=0:assert slots.setdefault(t,masked)==masked
        exact=0;issues=[]
        for index,line in enumerate(applied):
            start=int(line['camera_tick']);end=int(applied[index+1]['camera_tick']) if index+1<len(applied) else r['tick']
            req=int(line['requested_word']);window=range(start+1,end+1)
            good=end-start==4 and all(slots.get(t)==req and (struct.unpack_from('<H',dump,44+4*t)[0]&247)==req for t in window)
            if good:exact+=1
            else:issues.append(index)
        result['rejection']=dict(reason=body['reason'],native=r,original_input_sha256=sha(dump),prior_applied_actions=len(applied),prior_strict_four_tick_masks=exact,prior_unqualified_windows=issues,explicit_treatment_sent=False)
    return result

if __name__=='__main__':
    folder=Path(sys.argv[1]);out=verify_case(folder)
    with (folder/'passive-proof.json').open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
