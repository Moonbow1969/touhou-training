import argparse,json,os,secrets,socket,time
from pathlib import Path
p=Path('/run/th07-route-state.sock')
if p.exists():raise RuntimeError('duplicate RAM probe')
state={'nonce':secrets.token_hex(32),'version':0,'pid':os.getpid()}
with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
 server.bind(str(p));server.listen()
 while True:
    peer,_=server.accept()
    with peer:
        cmd=peer.recv(64).decode().strip()
        if cmd=='advance':state['version']+=1;state['nonce']=secrets.token_hex(32)
        elif cmd!='read':raise ValueError(cmd)
        peer.sendall((json.dumps(state)+'\n').encode())
