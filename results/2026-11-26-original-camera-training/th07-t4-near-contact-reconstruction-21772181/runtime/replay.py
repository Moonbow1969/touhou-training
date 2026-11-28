import json,struct,subprocess,hashlib,sys,time
from pathlib import Path
here=Path.cwd();vm=here.parent.parent;root=here.parent;plan=json.loads((here/'registration.json').read_bytes())
sys.path.insert(0,str(root));from stock_gate import decode
source={r['tick']:r for r in (json.loads(l) for l in (root/'credit/decisions.ndjson').read_bytes().splitlines()) if r.get('stage')==1}
end=plan['target']['horizon_end'];sha=lambda b:hashlib.sha256(b).hexdigest()
cmd=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(vm/'guest-known-hosts'),'-i',str(vm/'management-key'),'-p','24460','ubuntu@127.0.0.1','sudo','-n','python3','-u','/tmp/focus-relay.py']
(here/'ready').touch()
while not (here/'go').exists():time.sleep(.03)
with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc,(here/'decisions.ndjson').open('x',buffering=1) as log,(here/'cameras.bin').open('xb') as pixels:
    goal=4
    while True:
        hdr=proc.stdout.read(32);assert len(hdr)==32
        k,idx,t,word,L,B,ns=struct.unpack('<6IQ',hdr)
        assert k==1
        raw=proc.stdout.read(46280);assert len(raw)==46280
        stage,mode=struct.unpack_from('<II',raw,46272);ph=decode(raw[46088:46272]);pixels.write(raw)
        row=dict(tick=t,index=idx,word=word,spares=L,bombs=B,ns=ns,stage=stage,flags=mode,phase_pair=ph,camera_sha256=sha(raw[:13824]),rgb_sha256=sha(raw[13824:46080]))
        factual=source.get(t,{})
        same_native=all(row[k]==factual.get(k) for k in ['tick','index','word','spares','bombs','stage','flags','phase_pair'])
        row.update(exact_native=same_native,exact_gray_hud=row['camera_sha256']==factual.get('camera_sha256'),exact_rgb=row['rgb_sha256']==factual.get('rgb_sha256'))
        if not same_native or t!=goal or t==end:
            row['endpoint']='h64' if same_native and t==goal==end else 'technical-divergence'
            request=0x10000000
        else:
            request=factual['applied_mask'];row['applied_mask']=request
        print(json.dumps(row),file=log);proc.stdin.write(struct.pack('<I',request));proc.stdin.flush()
        if 'endpoint' in row:break
        goal+=4
    proc.stdin.close();assert proc.wait(timeout=20)==0
(here/'complete').touch()
