import socket,struct,sys
s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);s.connect('/var/tmp/th07-original-branch/native-v6/capture-direction-21772181/policy.sock')
with s,s.makefile('rb') as f:
 while True:
  h=f.read(32)
  if len(h)!=32:raise EOFError('missing original camera')
  k=struct.unpack('<I',h[:4])[0];im=f.read(46280) if k in (1,4) else b''
  sys.stdout.buffer.write(h+im);sys.stdout.buffer.flush()
  if k in (2,3,4,5):break
  a=sys.stdin.buffer.read(4)
  if len(a)!=4:raise EOFError('no actor command')
  s.sendall(a)
  if a in (struct.pack('<I',0x80000000),struct.pack('<I',0x10000000)):break
