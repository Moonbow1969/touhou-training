"""Run one step-indexed engineering tape; no original key is invented for prefix reconstruction."""
import hashlib,json,os,struct,subprocess,sys,time
from pathlib import Path
import numpy as np, torch
from stock_gate import decode,validate
arm=sys.argv[1];root=Path.cwd();vm=root.parent;out=root/arm;out.mkdir()
plan=json.loads((root/'registration.json').read_bytes());assert arm in plan['phases']
torch.set_num_threads(1)
model=torch.jit.load('parent.ts',map_location='cpu').eval()
def sha(x):return hashlib.sha256(x).hexdigest()
assert sha(Path('parent.ts').read_bytes())==plan['pure_visual_parent_sha256']
rng=torch.Generator().manual_seed(plan['controller_seed'] if arm in ('origin','live','reconstruct') else plan['continuation_seed'])
def save(n,v): (out/n).write_text(json.dumps(v)+'\n')
origin=arm=='origin';prefix=arm in ('live','reconstruct');target=4 if origin or prefix else 2200
def book(phase):return [json.loads(q) for q in (root/phase/'decisions.ndjson').read_bytes().splitlines()]
if arm=='reconstruct':
    canonical={q['tick']:q for q in book('live')}
side=arm.split('-')[0]
previous=None
if side in ('A','B'):
    prev=(root/('live' if side=='A' else 'reconstruct')/'prior-gray-at-pivot.bin').read_bytes()
    previous=torch.from_numpy(np.frombuffer(prev,np.uint8).copy()).reshape(112,96).float()/255
test=arm[2:] if side in ('A','B') else None
def direction(word):
    return ((bool(word&32)-bool(word&16)+1)*3)+(bool(word&128)-bool(word&64)+1)
def mask(move,focus,shoot,bomb=0):return (16,0,32)[move//3]|(64,0,128)[move%3]|(int(focus)*4)|int(shoot)|(int(bomb)*2)
port=plan['guest_loopback_port']
cmd=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o',f'UserKnownHostsFile={vm/"guest-known-hosts"}','-i',str(vm/'management-key'),'-p',str(port),'ubuntu@127.0.0.1','sudo','-n','python3','-u','/tmp/focus-relay.py']
(out/'ready').touch();limit=time.monotonic()+100
while not (out/'start').is_file():
    if time.monotonic()>limit:raise TimeoutError("No source handoff")
    time.sleep(.03)
with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc,(out/'decisions.ndjson').open('x',buffering=1) as log,(out/'cameras.bin').open('xb') as tape,torch.inference_mode():
    def finish(q,why,code):
        q['endpoint']=why;print(json.dumps(q),file=log);proc.stdin.write(struct.pack('<I',code));proc.stdin.flush()
    prior=None
    while True:
        hdr=proc.stdout.read(32)
        if len(hdr)!=32:raise EOFError('Missing original witness')
        k,index,t,word,spares,bombs,ns=struct.unpack('<6IQ',hdr);q=dict(kind=k,tick=t,index=index,word=word,spares=spares,bombs=bombs,ns=ns)
        if k in (2,3,5):print(json.dumps(q),file=log);break
        raw=proc.stdout.read(46272)
        if len(raw)!=46272 or k not in (1,4):raise ValueError('Partial original camera')
        tape.write(raw);ph=decode(raw[-184:]);q.update(phase_pair=ph,camera_sha256=sha(raw[:13824]),rgb_sha256=sha(raw[13824:46080]),gui_pointer=struct.unpack_from('<I',raw,46080)[0],message=struct.unpack_from('<i',raw,46084)[0])
        if t!=target or (prior is not None and word!=prior):
            finish(q,'technical-native-key-or-clock-divergence',0x10000000);break
        cur=torch.from_numpy(np.frombuffer(raw[:10752],np.uint8).copy()).reshape(112,96).float()/255
        if previous is None:previous=cur
        if arm=='reconstruct':
            witness=canonical.get(t,{})
            q['same_native_as_original']=all(q[x]==witness.get(x) for x in ('tick','phase_pair','gui_pointer','message','word','spares','bombs'))
            q['same_legacy_image']=q['camera_sha256']==witness.get('camera_sha256');q['same_rgb']=q['rgb_sha256']==witness.get('rgb_sha256')
            if not q['same_native_as_original']:
                finish(q,'technical-physical-reconstruction-divergence',0x10000000);break
        if origin or (prefix and t==2200):
            if origin and (t,spares,bombs,ph[1]['power'])!=(4,2,3,0):
                finish(q,'technical-opening-stock',0x10000000);break
            if not origin:
                try:validate(ph,q)
                except ValueError as e:
                    q['rejection']=str(e);finish(q,'no-eligible-t2200-state',0x10000000);break
            (out/'prior-gray-at-pivot.bin').write_bytes((previous*255).round().byte().numpy().tobytes())
            (out/'presample-rng.bin').write_bytes(rng.get_state().numpy().tobytes())
            save('pivot.json',q);finish(q,'save-same-state',0x80000000);break
        if not prefix and t==2360:finish(q,'horizon',0x10000000);break
        if arm=='reconstruct':
            applied=canonical[t]['applied_mask']
        elif prefix or test in ('learned-left','learned-right'):
            heads=model(torch.stack((cur,(cur-previous).abs()))[None])
            a=[int(torch.multinomial(h.softmax(1),1,generator=rng)) for h in heads[:4]]
            q['sampled']=a;move,focus,shoot,bomb=a
            if test is not None:
                if t<2216:move=3 if test.endswith('left') else 5
                bomb=0
            applied=mask(move,focus,shoot,bomb)
        else:
            applied=plan["fixed_tapes"][test][(t-2200)//4]
        q["applied_mask"]=applied;print(json.dumps(q),file=log);proc.stdin.write(struct.pack('<I',applied));proc.stdin.flush()
        prior=applied;target=t+4;previous=cur
    proc.stdin.close()
    if proc.wait(timeout=12):raise RuntimeError('Original relay did not finish')
(out/'complete').touch()
