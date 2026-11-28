from pathlib import Path
import tarfile,io,json,hashlib,sys,subprocess,re,time
w=Path(__file__).resolve().parent;repo=w.parents[3];out=repo/'outputs/touhou-vision-261126/th07-t4-near-contact-reconstruction-21772181'
sys.path.insert(0,str(w.parent/'ordinary-no-bomb-series'));from series import remote
v=(w.parent/'ordinary-anchor-21772181/vm.private.txt').read_text().strip();assert re.fullmatch(r'/var/tmp/toho-th07-branch-wh1\.[A-Za-z0-9]{8}',v)
d=v+'/focus/near-first-21772181'
buf=io.BytesIO()
files=[w/'replay.py',w/'run.sh',out/'registration.json',out/'factual-contact-selection.json']
with tarfile.open(fileobj=buf,mode='w:gz') as z:
    for p in files:
        b=p.read_bytes()
        if p.suffix=='.sh':b=b.replace(b'\r\n',b'\n')
        info=tarfile.TarInfo(p.name);info.size=len(b);z.addfile(info,io.BytesIO(b))
pid=remote('set -eu; umask 077; test ! -e '+d+'; mkdir '+d+'; cd '+d+'; tar xzf -; bash -n run.sh; nohup bash run.sh >controller.log 2>&1 </dev/null & echo $! >pid; cat pid',buf.getvalue()).decode().strip();(out/'dispatch.json').write_text(json.dumps({'pid':int(pid),'utc_epoch':time.time()}));print('RECOVERY EXPERIMENT',pid,flush=True)
for _ in range(150):
    if remote('cd '+d+';test ! -f final-paused.jsonl ||echo ended').strip():break
    time.sleep(3)
f=out/'near-contact-original-evidence.tgz'
f.write_bytes(remote('cd '+d+'; tar czf - .'))
with tarfile.open(f) as z:
    (out/'source').mkdir(exist_ok=True);z.extractall(out/'source',filter='data')
print('SEALED',f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
