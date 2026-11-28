"""One isolated original engineering launch behind both preceding Accelerator source closures."""
import hashlib,io,json,re,subprocess,sys,tarfile,time
from pathlib import Path
w=Path(__file__).resolve().parent;repo=w.parents[3];study=repo/'outputs/touhou-vision-261126/th07-native-route-direction';out=repo/'outputs/touhou-vision-261126/th07-ordinary-t4-full-credit-pilot-21772181'
sys.path.insert(0,str(w.parent/'ordinary-no-bomb-series'))
from series import remote
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(path,v):path.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
def launch():
    for name in ['accelerator-replenishment','accelerator-adaptive']:
        if not (study/name/'stop.json').is_file():raise RuntimeError('Active prior cohort: '+name)
    assert not (w/'vm.private.txt').exists()
    ref=(w.parent/'ordinary-route-21772101/vm.private.txt').read_text().strip();assert re.fullmatch(r'/var/tmp/toho-th07-branch-m1\.[A-Za-z0-9]{8}',ref)
    files=['record_actor.c','native_input.c','archive.h','phase_wire.h','passive_fields.h','resource_view.h','guest_21770511.py','relay.py','qmp.py','stock_gate.py','policy.py','run.sh','verify_whole.py']
    digest=sha((out/'registration.json').read_bytes());assert digest=='a5cdf0913084a2079d8a958e5331a4b786bbc62f12f4cfd7210b73e82d4043eb'
    dump(out/'execution-binding.json',{'registration_sha256':digest,'files':{n:sha((w/n).read_bytes()) for n in files+['start.sh','guest_admin.py','verify_menu.py','dispatch.py']}})
    check="""set -eu; a=$(awk '/MemAvailable:/{print $2}' /proc/meminfo); d=$(df -Pk /var/tmp|awk 'NR==2{print $4}'); echo $a $d; test $a -gt 8388608; test $d -gt 100663296; ! ss -H -ltn 'sport = :24460'|grep -q ."""
    obs=remote(check).decode().strip();dump(out/'resource-before.json',{'available_kib_and_free_kib':obs,'guest_mib':1664,'overlay_cap_bytes':7516192768,'cpu_set':[28,29],'port':24460})
    c=remote('umask 077; mktemp -d /var/tmp/toho-th07-branch-wh1.XXXXXXXX').decode().strip();assert re.fullmatch(r'/var/tmp/toho-th07-branch-wh1\.[A-Za-z0-9]{8}',c);(w/'vm.private.txt').write_text(c)
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as t:
        for n in files:t.add(w/n,arcname=n)
        for n in ['registration.json','execution-binding.json']:t.add(out/n,arcname=n)
    remote('set -eu; cd '+c+'; umask 077; mkdir focus; cd focus; tar xzf -; cc -O2 -pthread record_actor.c -ldl -lm -o original-actor; bash -n run.sh; ln '+ref+'/focus/parent.ts .; sha256sum original-actor parent.ts >binaries.sha256',buf.getvalue())
    remote('set -eu; cd '+c+'; for i in noble-server-cloudimg-amd64.img native-v6.fs th07.iso immutable-media.sha256; do ln '+ref+'/"$i" "$i"; done; cat >start.sh; chmod 700 start.sh; ./start.sh',(w/'start.sh').read_bytes())
    subprocess.run([sys.executable,str(w/'menu_go.py')],check=True)
    pid=remote('cd '+c+'/focus && cat >engineering-menu.json && (nohup bash run.sh >controller.log 2>&1 </dev/null & echo $! >controller.pid); cat controller.pid',(out/'engineering-menu.json').read_bytes()).decode().strip()
    dump(out/'dispatch.json',dict(pid=int(pid),seed=21772181,time=time.time()));print('ACTUAL FULL CREDIT CONTROLLER',pid,flush=True)
def collect():
    c=(w/'vm.private.txt').read_text().strip();assert re.fullmatch(r'/var/tmp/toho-th07-branch-wh1\.[A-Za-z0-9]{8}',c)
    if not remote('cd '+c+'/focus; test ! -s final-qmp.jsonl || echo finished').strip():return False
    # Receiver only reads a fixed allowlist, excluding host credentials, commercial assets, VM or actor weights.
    names="""find . -maxdepth 2 -type f \\( -name '*.bin' -o -name 'raw.tgz' -o -name 'prefix-witness.tgz' -o -name '*.ndjson' -o -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name 'disposition' -o -name 'complete' -o -name 'completed' -o -name 'physical-arms' -o -name 'original-start-utc' -o -name 'binaries.sha256' \\) -print0"""
    raw=remote('set -e; cd '+c+'/focus; '+names+' | tar czf - --null -T -')
    f=out/'actual-ordinary-evidence.tgz';f.write_bytes(raw)
    folder=out/'source';folder.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as a:a.extractall(folder,filter='data')
    if not (folder/'disposition').exists():(folder/'disposition').write_text('technical-host-or-original-worker-exit')
    from verify_whole import audit
    result=audit(folder);result.update(source_sha256=sha(raw),archive_bytes=len(raw));dump(out/'whole-credit-audit.json',result)
    print('SEALED',result['outcome'],result['source_sha256'],flush=True);return True
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='collect':collect()
    else:
        launch()
        for _ in range(1100):
            if collect():break
            time.sleep(4)
