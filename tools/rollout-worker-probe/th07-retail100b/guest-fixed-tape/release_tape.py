"""Future isolated engineering only. The SSH relay command must address the registered fresh guest."""
import argparse
import hashlib
import struct
import subprocess
from pathlib import Path

HEADER=struct.Struct("<6IQ")
TAPE="05c544ae282d918519fef582bf33baf90e002cad15b8ef3fc3064b049e2422de"
def exact(f,n):
    b=f.read(n)
    if len(b)!=n:raise EOFError(f"Received {len(b)} of {n} expected bytes")
    return b
def main(mode,tape,directory,command):
    words=tape.read_bytes()
    if hashlib.sha256(words).hexdigest()!=TAPE:raise ValueError("Wrong registered tape")
    import json
    masks=struct.unpack("<30H",words);directory.mkdir(exist_ok=False)
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc, (
            directory/"external-receipts.jsonl").open("x") as log:
        for i in range(31):
            k,seq,tick,old,spares,bombs,ns=HEADER.unpack(exact(proc.stdout,32))
            received=exact(proc.stdout,13824) if k in (1,4) else b""
            print(json.dumps(dict(kind=k,index=seq,tick=tick,old_word=old,spares=spares,bombs=bombs,
                  camera_sha256=hashlib.sha256(received).hexdigest() if received else None)),file=log,flush=True)
            if k==2 and i:break
            if (k,seq,tick)!=(4 if i==30 else 1,31+i,128+4*i):raise ValueError("Wrong clock or packet order")
            if i==30:break
            word=({"local":0x10010000,"relay":0x10020000}[mode] if i==0 else masks[i])
            proc.stdin.write(struct.pack("<I",word));proc.stdin.flush()
            if mode=="local":break
        proc.stdin.close()
        if proc.wait(timeout=10):raise ValueError("Engineering transport failed")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("local","relay"));p.add_argument("tape",type=Path);p.add_argument("directory",type=Path)
    p.add_argument("command",nargs=argparse.REMAINDER);a=p.parse_args()
    if not a.command:p.error("Pass the prequalified relay command")
    main(a.mode,a.tape,a.directory,a.command)
