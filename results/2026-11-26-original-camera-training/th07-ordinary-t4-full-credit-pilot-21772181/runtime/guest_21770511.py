from pathlib import Path
import hashlib,json,socket,struct,sys,subprocess,os,time
v=Path('/var/tmp/th07-original-branch/native-v6');d=v/'capture-direction-21772181';s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);sp=d/'policy.sock';s.bind(str(sp));os.chmod(sp,0o600);s.listen(2)
err=(d/'actor.err').open('xb');p=subprocess.Popen(['chroot',str(v/'wine'),'/usr/bin/env','HOME=/root','DISPLAY=:73','/direction-probe-21772181','2','15000'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err)
time.sleep(.2);assert p.poll() is None;(d/'transport-ready').touch()
def exact(f,n):
 data=f.read(n)
 if len(data)!=n:raise EOFError((len(data),n))
 return data

from time import monotonic_ns
log=(d/'display-handoff.csv').open('x',buffering=1)
log.write('decision,tick,ordinal,render_request,read_request,source_tick_before,source_tick_after,sha256\n')
def packet():
 h=exact(p.stdout,32);k,*_=struct.unpack('<6IQ',h);obs=exact(p.stdout,46280) if k in (1,4) else b''
 return k,h+obs
def accept():
 c,_=s.accept();return c,c.makefile('rb')
try:
 c,read=accept();(d/'prefix-client-attached').touch()
 while True:
  k,body=packet(); c.sendall(body)
  if k in (2,3,4,5):break
  mask=exact(read,4)
  if mask==struct.pack('<I',0x80000000):
   p.stdin.write(mask);p.stdin.flush()
   c.shutdown(socket.SHUT_RDWR);read.close();c.close()
   tick=struct.unpack_from('<I',body,8)[0]
   assert tick in (4,2200)
   (d/f'selected-camera-{tick}.bin').write_bytes(body)
   (d/f'ready-for-snapshot-{tick}').touch()
   c,read=accept();c.sendall(body);mask=exact(read,4)
  p.stdin.write(mask);p.stdin.flush()
  if mask==struct.pack('<I',0x10000000):break
finally:
 p.stdin.close();rc=p.wait(timeout=12);(d/'worker-exit.txt').write_text(str(rc));err.close()
