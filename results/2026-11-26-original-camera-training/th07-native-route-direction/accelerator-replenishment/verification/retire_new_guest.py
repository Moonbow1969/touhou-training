"""Guarded QMP checkpoint, original-process quit, and cold re-open proof for only a NEW supplement guest."""
import json,os,re,shutil,socket,subprocess,sys,time
from pathlib import Path
def invoke(argv):return subprocess.check_output(argv,text=True).strip()
def audit(root,seed,sha):
    root=Path(root).resolve();seed=int(seed)
    pool=[21772131,21772133,21772135,21772137,21772139,21772141];i=pool.index(seed)
    tag=f'rr{i+1}'
    assert re.fullmatch(r'/var/tmp/toho-th07-branch-'+tag+r'\.[A-Za-z0-9]{8}',str(root)) and re.fullmatch('[0-9a-f]{64}',sha)
    trace=root/'focus'; assert json.loads((trace/'registration.json').read_bytes())['credit_id']==seed
    assert json.loads((trace/'final-qmp.jsonl').read_text().splitlines()[-1])['status']['running'] is False
    name=(root/'container-name.txt').read_text().strip();cid=(root/'container-id').read_text().strip()
    assert name=='moonbow-th07-branch-'+tag+'-'+root.name.split('.')[-1] and re.fullmatch('[0-9a-f]{64}',cid)
    di=json.loads(invoke(['docker','inspect',cid]))[0]; assert di['Name']=='/'+name and di['State']['Running'] and di['HostConfig']['CpusetCpus']=='28,29'
    assert any(m['Source']==str(root) and m['Destination']=='/case' for m in di['Mounts'])
    if shutil.disk_usage(root).free<96*2**30 or (root/'stage.qcow2').stat().st_size>4*2**30:raise RuntimeError("No space/headroom for new private final checkpoint; prior guest remains intact")
    anchor=f'th07-closure-{seed}'
    def conn(sock):
        s=socket.socket(socket.AF_UNIX);s.settimeout(160);s.connect(str(root/sock));f=s.makefile('rb');g=json.loads(f.readline());assert 'QMP' in g
        def command(cmd,**args):
            s.sendall(json.dumps(dict(execute=cmd,arguments=args)).encode()+b'\r\n')
            while True:
                msg=json.loads(f.readline())
                if 'error'in msg:raise RuntimeError(msg)
                if 'return'in msg:return msg['return']
        command('qmp_capabilities');return s,f,command
    s,f,q=conn('game-qmp.sock');assert q('query-status')['running'] is False and q('query-kvm')['enabled']
    def h(q,cmd):return q('human-monitor-command',**{'command-line':cmd})
    prior=h(q,'info snapshots');assert anchor not in prior
    tm=time.monotonic();assert not h(q,'savevm '+anchor).strip();selapsed=time.monotonic()-tm
    assert anchor in h(q,'info snapshots') and not q('query-status')['running']
    tm=time.monotonic();assert not h(q,'loadvm '+anchor).strip();relap=time.monotonic()-tm
    assert not q('query-status')['running'] and anchor in h(q,'info snapshots')
    with (root/'stage.qcow2').open('rb') as checkpoint:os.fsync(checkpoint.fileno())
    q('quit');s.close();f.close()
    subprocess.run(['docker','wait',cid],timeout=30,check=True,stdout=subprocess.PIPE)
    assert not json.loads(invoke(['docker','inspect',cid]))[0]['State']['Running']
    # Reuse exact virtual machine and device layout, but a unique paused QEMU and Unix QMP socket.
    reopened=name+'-reopen';rcmd=list(di['Config']['Cmd'])
    assert rcmd.count('unix:/case/game-qmp.sock,server=on,wait=off')==1
    rcmd[rcmd.index('unix:/case/game-qmp.sock,server=on,wait=off')]='unix:/case/verify-qmp.sock,server=on,wait=off'
    rcmd[rcmd.index('file:/case/guest-console.log')]='file:/case/verify-console.log'
    rcmd+=['-S','-loadvm',anchor]
    mounts=[]
    for m in di['Mounts']:
        if m['Type']=='bind':
            mounts+=['--mount',f"type=bind,src={m['Source']},dst={m['Destination']}"+(',readonly' if not m['RW'] else '')]
    owner=di['Config']['User'];group=str(os.stat('/dev/kvm').st_gid)
    cid2=invoke(['docker','run','-d','--name',reopened,'--init','--network','host','--cpuset-cpus=28,29','--cpus=2','--ulimit','fsize=7516192768:7516192768','--memory=2300m','--pids-limit=128','--read-only','--tmpfs','/tmp:mode=1777,size=64m','--cap-drop','ALL','--security-opt','no-new-privileges','--device','/dev/kvm','--user',owner,'--group-add',group,*mounts,di['Image'],*rcmd])
    assert re.fullmatch('[0-9a-f]{64}',cid2)
    for _ in range(60):
        if (root/'verify-qmp.sock').is_socket():break
        time.sleep(.25)
    s2,f2,qq=conn('verify-qmp.sock')
    assert not qq('query-status')['running'] and qq('query-kvm')['enabled'] and anchor in h(qq,'info snapshots')
    snapinfo=h(qq,'info snapshots');qq('quit');s2.close();f2.close()
    subprocess.run(['docker','wait',cid2],timeout=30,check=True,stdout=subprocess.PIPE)
    state=json.loads(invoke(['docker','inspect',cid2]))[0]['State']
    assert not state['Running'] and state['ExitCode']==0
    qfile=root/'stage.qcow2';assert qfile.stat().st_size<7*2**30
    res=dict(seed=seed,source_sha256=sha,closure_anchor=anchor,original_paused_then_clean_quit=True,first_private_container=cid,cold_reopen_container=cid2,paused_only_cold_restore_verified=True,previous_snapshots_retained=snapinfo,closure_save_seconds=selapsed,same_process_restore_seconds=relap,overlay_bytes=qfile.stat().st_size,available_kib_after=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]),cold_reopen_exitcode=state['ExitCode'])
    (root/'closure-reopen-receipt.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res))
if __name__=='__main__':audit(*sys.argv[1:])
