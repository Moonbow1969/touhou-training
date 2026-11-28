"""Qualify native contact timing independently of an explicitly unobserved auxiliary pose."""
import csv
import hashlib
import io
import json
import struct
import tarfile
import zlib

import numpy as np

AMENDMENT='911c6232df32c904f9515550f44490adefb740631b2a364f2c618eb62e1a2835'

def require(value, reason):
    if not value:
        raise ValueError(reason)

def journal(get):
    buf=get('events.bin')
    lanes=[bytearray(),bytearray()]
    i=seq=0
    while i<len(buf):
        entry,lane,n=struct.unpack_from('<III',buf,i)
        require(entry==seq and lane<2 and 0<n<256,'archive journal framing')
        stop=i+12+n
        require(zlib.crc32(buf[i:stop])==struct.unpack_from('<I',buf,stop)[0],'archive journal CRC')
        lanes[lane].extend(buf[i+12:stop])
        i=stop+4;seq+=1
    require(i==len(buf) and seq==int(get('archive.sealed')),'journal end/seal')
    out=[]
    for name,data in zip(('native-input.csv','applied.csv'),lanes):
        original=get(name)
        require(original.split(b'\n',1)[1]==data,'journal CSV identity')
        out.append(list(csv.DictReader(io.StringIO(original.decode()))))
    return out

def inspect_outcome(raw,rows, fixed_pair=False):
    actions=[r for r in rows if 'applied_mask' in r]
    start,end=rows[0]['tick'],rows[-1]['tick']
    require([r['tick'] for r in actions]==list(range(start,end,4)), 'a decision clock is missing')
    with tarfile.open(fileobj=io.BytesIO(raw)) as z:
        names={m.name.removeprefix('./'):m for m in z.getmembers() if m.isfile()}
        def get(n):
            require(n in names,'missing sealed game record '+n)
            return z.extractfile(names[n]).read()
        live,acks=journal(get)
        states=np.frombuffer(get('phase-native.bin'),'<i4').reshape(-1,25)
        words=np.frombuffer(get('practice-record-prefix.bin')[44:],'<u2').reshape(-1,2)
    require(end< len(states) and end+1==len(words),'source record clock extent')
    lookup={int(r['camera_tick']):r for r in acks if start<=int(r['camera_tick'])<end}
    require(len(lookup)==len(actions),'all causal action acknowledgments required')
    for r in actions:
        t=r['tick'];a=lookup.get(t);w=r['applied_mask']
        require(a and int(a['frozen_tick'])==int(a['applied_tick'])==t and int(a['requested_word'])==w and
                int(a['freeze_start_ns'])<=int(a['apply_ns'])<=int(a['resume_ns']),'command was not physically acknowledged at its clock')
        require(np.all(words[t+1:min(end,t+4)+1,0]==w),'physical input slot mismatch')
    ix=np.arange(start,end+1)
    known=(states[ix,23]==1)&(states[ix,24]==0)
    missing=ix[~known].tolist()
    hits=ix[1:][(words[ix[1:],1]&2)!=0].tolist()
    require((hits and 0<=end-hits[0]<=4 and rows[-1]['kind'] in (1,4)) or
            (not hits and end==start+160 and rows[-1].get('endpoint')=='horizon'),'ambiguous contact or horizon')
    require((not missing or not fixed_pair) and len(missing)<=1,'missing native state budget or fixed duplicate')
    evidence=[]
    for t in missing:
        require(states[t,23]==states[t,24]==0,'conflicting passive measurement')
        require(t>start+16 and t%4 not in (0,3) and end-t>16 and all(abs(t-h)>16 for h in hits),'gap at protected clock')
        a,b=states[t-1],states[t+1]
        require(all(x[23]==1 and x[24]==0 and x[9]==x[11]==x[12]==0 for x in [a,b]),'missing playable state brackets')
        require(np.array_equal(a[[5,6,7,8]],b[[5,6,7,8]]) and words[t,1]==0,'resource or event ambiguity')
        ab=[[r for r in live if int(r['tick'])==u] for u in (t-1,t+1)]
        require(all(ab), 'missing live adjacent words')
        def meta(r):
            return tuple(int(r[n]) for n in ('lives','bombs','misses','bombs_used','rank','shot','stage','continues','retry'))
        bound=meta(ab[0][0])
        require(all(meta(r)==bound and int(r['tick'])==int(r['stageclock'])==int(r['event_index'])
                    for rr in ab for r in rr),'unstable resources or clock')
        for rr,u in zip(ab,(t-1,t+1)):
            require(all(int(r['word'])==int(r['record_slot'])==words[u,0] and
                        int(r['previous_word'])==int(r['previous_slot'])==words[u-1,0] for r in rr),'adjacent original key mismatch')
        evidence.append(dict(tick=t, pose=None, instantaneous_state=None, original_word=int(words[t,0]), original_event=int(words[t,1]),
                             previous_word_confirmed_by_next_live_row=True, adjacent_lives_bombs_misses_casts=list(bound[:4])))
    return dict(outcome_exact=True,state_complete=not missing,passive_gaps=evidence,unknown_pose_ticks=missing,
                applied_decisions=len(actions), native_input_slots=end-start,contact_tick=hits[0] if hits else None, endpoint_tick=end)
