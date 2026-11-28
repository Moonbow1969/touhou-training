"""Pure gray four-head parent from a single t4 opening snapshot to the true stock endpoint."""
from pathlib import Path
import hashlib,json,subprocess,sys,struct,time
import numpy as np
import torch
from stock_gate import decode
root=Path.cwd();vm=root.parent;role=sys.argv[1];assert role in ('origin','credit')
plan=json.loads((root/'registration.json').read_bytes());out=root/role;out.mkdir()
def sha(b):return hashlib.sha256(b).hexdigest()
assert sha((root/'parent.ts').read_bytes())==plan['parent_sha256']
torch.set_num_threads(1);m=torch.jit.load('parent.ts',map_location='cpu').eval();rng=torch.Generator().manual_seed(plan['seed'])
cmd=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(vm/'guest-known-hosts'),'-i',str(vm/'management-key'),'-p',str(plan['port']),'ubuntu@127.0.0.1','sudo','-n','python3','-u','/tmp/focus-relay.py']
(out/'ready').touch();start=time.monotonic()
while not (out/'start').exists():
    if time.monotonic()-start>180:raise TimeoutError('initial source release')
    time.sleep(.03)
last=None;prev=None;phstage=1;last_t=0;issues=[]
with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc,(out/'decisions.ndjson').open('x',buffering=1) as log,(out/'cameras.bin').open('xb') as pixels,torch.inference_mode():
    while True:
        hdr=proc.stdout.read(32)
        if len(hdr)!=32:raise EOFError('missing true native terminal')
        k,idx,t,word,L,B,ns=struct.unpack('<6IQ',hdr);q=dict(kind=k,index=idx,tick=t,word=word,spares=L,bombs=B,ns=ns,stage=phstage)
        if k in (2,3,5):
            q.update(endpoint={2:'native-game-over',3:'native-ending',5:'unexpected-mode'}[k]);(out/'endpoint.json').write_text(json.dumps(q));print(json.dumps(q),file=log);break
        raw=proc.stdout.read(46280)
        if len(raw)!=46280:raise EOFError('incomplete camera')
        stage,mode=struct.unpack_from('<II',raw,46272);ph=decode(raw[46088:46272]);q.update(stage=stage,flags=mode,phase_pair=ph,camera_sha256=sha(raw[:13824]),rgb_sha256=sha(raw[13824:46080]))
        pixels.write(raw)
        if k==4:
            q['endpoint']='60000-native-tick-truncation';print(json.dumps(q),file=log);(out/'endpoint.json').write_text(json.dumps(q));break
        if k!=1:raise ValueError('unknown packet')
        if last is None:
            if (t,stage,L,B,ph[1]['power'])!=(4,1,2,3,0):raise ValueError('opening stock/rank missing')
        elif stage==phstage:
            if (t,word)!=(last_t+4,last):issues.append(dict(stage=stage,tick=t,previous_tick=last_t,desired=last,observed=word))
        elif stage!=phstage+1:raise ValueError('unverified original stage progression')
        if stage!=phstage:prev=None
        phstage=stage;last_t=t
        if role=='origin':
            q['endpoint']='opening-snapshot';print(json.dumps(q),file=log);(out/'pivot.json').write_text(json.dumps(q));proc.stdin.write(struct.pack('<I',0x80000000));proc.stdin.flush();break
        cur=torch.from_numpy(np.frombuffer(raw[:10752],np.uint8).copy()).reshape(112,96).float()/255
        if prev is None:prev=cur
        h=m(torch.stack((cur,(cur-prev).abs()))[None])
        a=[int(torch.multinomial(l.softmax(1),1,generator=rng)) for l in h[:4]]
        move,focus,shoot,bomb=a
        mask=(16,0,32)[move//3]|(64,0,128)[move%3]|(focus*4)|shoot|(bomb*2)
        q.update(sampled=a,logp=[float(l.log_softmax(1)[0,y]) for l,y in zip(h[:4],a)],value=float(h[4].flatten()[0]),applied_mask=mask)
        print(json.dumps(q),file=log);proc.stdin.write(struct.pack('<I',mask));proc.stdin.flush();prev=cur;last=mask
    proc.stdin.close()
    if proc.wait(timeout=20):raise RuntimeError('driver relay exited')
(out/'cadence-issues.json').write_text(json.dumps(issues));(out/'complete').touch()
