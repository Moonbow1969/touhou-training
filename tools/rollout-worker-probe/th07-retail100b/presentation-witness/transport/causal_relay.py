"""Take a previously registered live ordinal before forwarding each immutable engineering input."""
import hashlib
import json
from pathlib import Path
import socket
import struct
import sys
import time

P=Path("/var/tmp/th07-original-branch/native-v6")
ROOT=P/"wine/tmp/render-engineering"
NATIVE=P/"capture-direction-21769802"
header=struct.Struct("<6IQ")
meta=struct.Struct("<16I3Q")
def live(mode):
    if mode not in ('local','host'): raise ValueError(mode)
    words=(ROOT/"reference-words.bin").read_bytes()
    assert hashlib.sha256(words).hexdigest()=="05c544ae282d918519fef582bf33baf90e002cad15b8ef3fc3064b049e2422de"
    masks=struct.unpack("<30H",words)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(str(NATIVE/"policy.sock"))
        f=sock.makefile("rb")
        with (ROOT/"handoff.ndjson").open("x",buffering=1) as log:
            for i in range(31):
                pkt=f.read(32);k,seq,t,old,spares,bombs,ns=header.unpack(pkt)
                if (k,seq,t)!=(4 if i==30 else 1,31+i,128+4*i):
                    raise ValueError(f"Unexpected real endpoint or phase ({k},{seq},{t})")
                raw=f.read(13824);assert len(raw)==13824
                get_ns=time.monotonic_ns()
                r=dict(index=seq,t=t,actual_raw_camera_sha256=hashlib.sha256(raw).hexdigest(),captured_ns=ns,
                       native_packet_received_ns=get_ns,stock=[spares,bombs],old_word=old)
                if not i:
                    pending=ROOT/"arm.pending";pending.write_bytes(pkt);pending.rename(ROOT/"arm.native")
                    while not (ROOT/"armed.ack").is_file():
                        if time.monotonic_ns()-get_ns>80000000:raise ValueError("No native t128 server-ordered arm acknowledgement")
                        time.sleep(.0003)
                    ack=[int(v) for v in (ROOT/"armed.ack").read_text().strip().split(",")]
                    if ack[:2]!=[t,old]:raise ValueError("The native clock/word changed during arming")
                    r["armed_ack"]=ack
                if i:
                    j=t-130;path=ROOT/f"slot-{j:03d}.bin"
                    while not path.is_file():
                        if time.monotonic_ns()-get_ns>60000000:
                            raise ValueError(f"No causally confirmed ordinal {j} at t{t}")
                        time.sleep(.0003)
                    buf=path.read_bytes()
                    if len(buf)!=88+13824:raise ValueError("Incomplete camera handoff")
                    vals=meta.unpack_from(buf);before=vals[4:9];after=vals[9:14]
                    if vals[:2]!=(j,t) or not before[4] or not after[4] or not (
                            before[1]==after[1]==1 and t-2<=before[0]<=after[0]<=t):
                        raise ValueError(f"Unverified capture order/native age at t{t}: {before}, {after}")
                    r.update(ordinal=j,render_request=vals[2],read_request=vals[3],
                             source_tick_before=before[0],source_tick_after=after[0],source_word=after[2],
                             source_previous=after[3],source_capture_ns=vals[17],causal_ready_ns=vals[18],
                             handoff_camera_sha256=hashlib.sha256(buf[88:]).hexdigest())
                if mode=="host":
                    selected=buf[88:] if i else raw
                    r["packet_to_host_ns"]=time.monotonic_ns()
                    sys.stdout.buffer.write(pkt+selected)
                    sys.stdout.buffer.flush()
                    if i<30 and struct.unpack("<I",sys.stdin.buffer.read(4))[0]!=masks[i]:
                        raise ValueError("Remote immutable input mismatch")
                    r["host_reply_ns"]=time.monotonic_ns()
                r["forward_ns"]=time.monotonic_ns()
                if i<30:
                    r["requested_word"]=masks[i]
                    sock.sendall(struct.pack("<I",masks[i] if i else 0x10020000))
                print(json.dumps(r),file=log)
if __name__=="__main__":live(sys.argv[1])
