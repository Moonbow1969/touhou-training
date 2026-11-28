"""Build two prospective engineering transports into one previously qualified passive observer. No device access."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct


PARENT={"record_actor.c":"7f5899e7b519ac36e2b263671ccb99c114d7eb9c7bb10c00f95153fb51204358",
        "guest.py":"1f36a4bfd137ff0dbe2e9c12d86bb98725b61abdeaa8f26779ad4d4a886a346e",
        "relay.py":"4ce1846332c86b5c5edb6f6153f5c1683c5aaeb451f914737104bd166e44c574"}
TAPE="05c544ae282d918519fef582bf33baf90e002cad15b8ef3fc3064b049e2422de"

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def once(s,old,new):
    if s.count(old)!=1:raise ValueError("Unexpected engineering parent: "+old[:80])
    return s.replace(old,new)


def build(parent,tape,out):
    if sha(tape)!=TAPE or any(sha(parent/n)!=v for n,v in PARENT.items()):
        raise ValueError("The immutable native tape or a parent transport source changed")
    out.mkdir(exist_ok=False)
    for p in parent.iterdir():
        if p.is_file() and p.name.endswith((".h",".c",".py")):shutil.copyfile(p,out/p.name)
    here=Path(__file__).resolve().parent
    shutil.copyfile(here/"guest_tape.h",out/"guest_tape.h")
    words=struct.unpack("<30H",tape.read_bytes())
    if any(x&~247 for x in words):
        raise ValueError("Unregistered key bits in the native source")
    (out/"tape_words.h").write_text("static const unsigned short gt_words[30]={"+",".join(map(str,words))+"};\n",newline="\n")
    f=out/"record_actor.c";s=f.read_text()
    s=once(s,'_Static_assert(sizeof(Packet)==32,"packet");','_Static_assert(sizeof(Packet)==32,"packet");\n#include "guest_tape.h"')
    a=s.index("        if(fwrite(&packet,1,sizeof(packet),stdout)!=sizeof(packet))return 11;")
    b=s.index("        if(is_terminal){",a)
    s=s[:a]+'''        if(gt.mode&&!gt_camera(&packet,gray,hud)){resume_game();return 71;}
        if(gt.mode!=GT_LOCAL){
'''+s[a:b]+'''        }
'''+s[b:]
    s=once(s,"uint32_t mask;\n        if(poll(&incoming,1,500)!=1 || fread(&mask,4,1,stdin)!=1)",
             "uint32_t mask=0;\n        if(gt.mode!=GT_LOCAL && (poll(&incoming,1,500)!=1 || fread(&mask,4,1,stdin)!=1))")
    needle="        if(mask==PW_REJECT){"
    s=once(s,needle,'''        if(mask==GT_REMOTE || mask==GT_LOCAL){
            if(!branch_wait||!gt_begin(mask,t,seq,first_policy_tick,&cap)||
               !gt_camera(&packet,gray,hud)){resume_game();return 71;}
        }
'''+needle)
    s=once(s,"        apply(mask);","""        if(gt.mode){
            const int received_remote_word=gt.mode==GT_REMOTE && !branch_wait;
            if(!gt_choose(seq,t,mask,received_remote_word,&mask)||!gt_schedule(t,mask,freeze_ns)){apply(0);resume_game();return 71;}
        }
        apply(mask);""")
    # GT markers contain bits disallowed by the existing game key check. Validate and
    # replace each with its actual low word before the original control decoder.
    section=s[s.index("        if(gt.mode){\n            const int received_remote_word"):s.index("        apply(mask);")]
    s=s.replace(section,"")
    s=once(s,"        if(mask&0x20000000u)",section+"        if(mask&0x20000000u)")
    s=once(s,"return pw_seal(rejected_packet)?0:68;","return pw_seal(rejected_packet)&&gt_seal()?0:68;")
    f.write_text(s,newline="\n")
    g=out/"guest.py";s=g.read_text()
    s=once(s,"  if mask==struct.pack('<I',0x10000000):break","""  if mask==struct.pack('<I',0x10010000):
   # Local C owns all 30 inputs and drains all photographs into its bounded in-memory bank.
   # This SSH connection ends at release. No external send/recv or acknowledgement per decision.
   c.shutdown(socket.SHUT_RDWR);read.close();c.close()
   if p.stdout.read(1)!=b'':raise RuntimeError('unexpected live output from local C tape')
   break
  if mask==struct.pack('<I',0x10000000):break""")
    g.write_text(s,newline="\n")
    r=out/"relay.py";s=once(r.read_text(),"(0x80000000,0x10000000)","(0x80000000,0x10000000,0x10010000)")
    r.write_text(s,newline="\n")
    (out/"source-manifest.json").write_text(json.dumps(dict(parent=PARENT,word_tape_sha256=TAPE,
      windows=30,base_native_tick=128,end_native_tick=248,freeze_deadline_ms=12,mode_tokens={"local":0x10010000,"remote":0x10020000},
      sources={f.name:sha(f) for f in out.iterdir() if f.is_file()}),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("parent","tape","output"):p.add_argument(key,type=Path)
    a=p.parse_args();build(a.parent,a.tape,a.output)
