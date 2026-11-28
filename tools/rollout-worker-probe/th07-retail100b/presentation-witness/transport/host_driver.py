import hashlib
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

tape=Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(tape).hexdigest()=="05c544ae282d918519fef582bf33baf90e002cad15b8ef3fc3064b049e2422de"
masks=struct.unpack("<30H",tape)
with Path(sys.argv[2]).open("x",buffering=1) as log, subprocess.Popen(sys.argv[3:],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
    for i in range(31):
        pkt=proc.stdout.read(32)
        if len(pkt)!=32: raise RuntimeError("Guest source ended at row %d"%i)
        kind,seq,t,old,spares,bombs,ns=struct.unpack("<6IQ",pkt)
        assert (kind,seq,t)==(4 if i==30 else 1,31+i,128+4*i)
        pixels=proc.stdout.read(13824)
        assert len(pixels)==13824
        received=time.monotonic_ns()
        digest=hashlib.sha256(pixels).hexdigest()
        sent=None
        if i<30:
            word=struct.pack("<I",masks[i])
            sent=time.monotonic_ns()
            proc.stdin.write(word)
            proc.stdin.flush()
        print(json.dumps(dict(index=seq,t=t,camera_sha256=digest,received_ns=received,sent_ns=sent,word=masks[i] if i<30 else None)),file=log)
    proc.stdin.close()
    if proc.wait(timeout=8): raise RuntimeError("Guest returned nonzero")
