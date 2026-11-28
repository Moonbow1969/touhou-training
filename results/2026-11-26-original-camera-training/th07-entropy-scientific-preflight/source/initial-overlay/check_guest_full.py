"""Run boot-only guest qualification and duplicate restore on our unique scoped guest."""
import io,sys,re,subprocess,time,shlex,json,hashlib,socket
from pathlib import Path
from datetime import datetime,timezone
scope=Path(__file__).resolve().parent
assert re.fullmatch(r'/var/tmp/toho-th07-route-ent\.[A-Za-z0-9]{8}',str(scope))
port=24451
def cmd(args,**kw):return subprocess.run(args,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=kw.pop('timeout',65),**kw).stdout
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
opts=['-o','BatchMode=yes','-o','ConnectTimeout=3','-o','ConnectionAttempts=1','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(scope/'guest-known-hosts'),'-i',str(scope/'management-key')]
def g(script):return cmd(['ssh','-p',str(port),*opts,'ubuntu@127.0.0.1','sudo -n bash -se'],input=script.encode()).decode().strip()
def sc(n):cmd(['scp','-q','-P',str(port),*opts,str(scope/n),'ubuntu@127.0.0.1:/tmp/'+n])
def qmp(verb,**kw):
 with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
    s.settimeout(85);s.connect(str(scope/'game-qmp.sock'))
    with s.makefile('rb') as fp:
        assert 'QMP' in json.loads(fp.readline())
        def send(name,arguments):
            s.sendall((json.dumps({'execute':name,'arguments':arguments})+'\n').encode())
            while True:
                r=json.loads(fp.readline())
                if 'error' in r:raise ValueError(r['error'])
                if 'return' in r:return r['return']
        send('qmp_capabilities',{});return send(verb,kw)
def halt():
 qmp('stop')
 assert qmp('query-status')['status']=='paused'
def hmp(command):
 out=qmp('human-monitor-command',**{'command-line':command})
 if out.strip():raise ValueError(out)
def ram(mode):
 code="import socket;s=socket.socket(socket.AF_UNIX);s.connect('/run/th07-route-state.sock');s.sendall("+repr(mode.encode())+");print(s.recv(2000).decode())"
 for _ in range(15):
    try:return json.loads(g('python3 -c '+shlex.quote(code)))
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError):time.sleep(.3)
 raise RuntimeError('no guest RAM witness')
def main():
 pin=scope/'guest-known-hosts'
 fp=cmd(['ssh-keygen','-lf',str(pin)]).decode().split()[1].encode()
 assert fp in (scope/'fresh-failed-console.log').read_bytes(), 'saved pin is not in the original guest serial witness'
 for attempt in range(240):
    try:
        assert g('id -u')=='0';break
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
        if attempt%10==0:
            detail=getattr(error,'stderr',b'') or b''
            print('auth_wait',attempt,detail.decode(errors='replace').strip(),flush=True)
        time.sleep(.5)
 else:raise RuntimeError('guest not reachable with the checked persisted host key')
 assert qmp('query-kvm') == {'enabled':True,'present':True}
 g('set -eu; ! pgrep -x th07.exe; old=/var/tmp/th07-original-branch; '
   'if test -e "$old"; then ! findmnt -rn -o TARGET | grep -F "$old"; '
   'test ! -e "$old.prequalified-artifacts"; mv "$old" "$old.prequalified-artifacts"; fi')

 for n in ('mount-only.sh','rgb-fixture','ram_witness.py','original-actor'):sc(n)
 media=g('bash /tmp/mount-only.sh')
 assert '35467eaf8dc7fc85f024f16fb2037255f151cefda33cf4867bc9122aaa2e80ca' in media and '5fe8d772191505bf208f966da8070ee0a9e0d0ee8567a8827ef3a362bcb0c287' in media

 loader=g('set -eu; v=/var/tmp/th07-original-branch/native-v6; '
          'install -m755 /tmp/original-actor "$v/wine/tool/route-real-actor"; '
          'chroot "$v/wine" /lib64/ld-linux-x86-64.so.2 --list /tool/route-real-actor >/tmp/native-loader; '
          'rc=0; chroot "$v/wine" /tool/route-real-actor >/tmp/native-noarg 2>&1 || rc=$?; '
          'test "$rc" = 1; ! pgrep -x th07.exe; sha256sum "$v/wine/tool/route-real-actor"')
 assert loader.split()[0]=='b608066f0c1e787a2263b5b77404ed011bdee6044adf10dd12e6f004cb9630b6'
 g("nohup python3 /tmp/ram_witness.py >/tmp/route-ram.log 2>&1 </dev/null &")
 base=ram('read');time.sleep(1)
 snap='route-guest-readiness';t=time.monotonic();halt();hmp('savevm '+snap);save_s=time.monotonic()-t;qmp('cont')
 restores=[]
 for _ in range(2):
    mutated=ram('advance');assert mutated['version']==1 and mutated['nonce']!=base['nonce']
    time.sleep(.5);t=time.monotonic();halt();hmp('loadvm '+snap);time_s=time.monotonic()-t;qmp('cont');t=time.monotonic()
    recovered=ram('read');assert recovered==base
    restores.append(dict(qmp_restore_seconds=time_s,guest_check_seconds=time.monotonic()-t,restored_sha256=hashlib.sha256(json.dumps(recovered,sort_keys=True).encode()).hexdigest(),changed_before_restore=True))
 halt()
 proof=dict(original_started=False,source_roles_admitted=0,engineering_kind='isolated KVM rootfs/fixture and duplicate RAM restore only',guest_host_key_checked_against_serial=True,guest_media_and_fixture=media.splitlines(),guest_original_actor_elf_sha256=loader.split()[0],qmp_save_seconds=save_s,duplicate_restores=restores,final_status=qmp('query-status')['status'],overlay_allocated_bytes=(scope/'stage.qcow2').stat().st_blocks*512,recorded_utc=datetime.now(timezone.utc).isoformat())
 (scope/'readiness.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
    try:halt()
    except Exception:pass
    raise
