"""Verify raw native clock samples, causal committed frame, and any delayed after-read."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

def audit(raw):
    reg=json.loads((raw/"registration.json").read_bytes())
    cases={}
    for arm in reg["arms"]:
        p=raw/arm/"display"
        records=defaultdict(list)
        for r in csv.DictReader((p/"native-brackets.csv").open()):
            r={key:int(v) for key,v in r.items()}
            expected=(r["read_mask"]==15 and r["stage"]==1 and r["tick"]==r["stageclock"]==r["reread_tick"]
                      and r["flags"]&11==1 and r["cursor"]==r["block"]+44+4*r["tick"] and
                      r["word"]==r["record"] and r["previous"]==r["previous_record"])
            assert expected==bool(r["verified"])
            records[r["ordinal"],r["phase"]].append(r)
        handoffs=[json.loads(x) for x in (p/"handoff.ndjson").read_text().splitlines()][1:]
        races=[]
        for hand in handoffs:
            j=hand["ordinal"]; bef=records[j,1]; aft=records[j,2]
            assert len(bef)==1 and 1<=len(aft)<=13
            assert bef[0]["verified"] and aft[-1]["verified"]
            assert [r["try"] for r in aft]==list(range(len(aft)))
            buf=(p/f"slot-{j:03d}.bin").read_bytes()
            u=struct.unpack_from("<16I3Q",buf)
            assert u[4]==bef[0]["tick"] and u[9]==aft[-1]["tick"]
            assert hashlib.sha256(buf[88:]).hexdigest()==hand["handoff_camera_sha256"]
            assert bef[0]["end_ns"]<=u[16]<=u[17]<=aft[0]["begin_ns"]<=aft[-1]["end_ns"]<=u[18]<=hand["forward_ns"]
            if len(aft)>1:
                assert all(not r["verified"] for r in aft[:-1])
                assert aft[-1]["begin_ns"]<u[17]+1500000
                assert aft[-1]["tick"]==bef[0]["tick"] or (aft[-1]["tick"]==bef[0]["tick"]+1 and aft[-1]["previous"]==bef[0]["word"])
                races.append(dict(ordinal=j,decision_tick=hand["t"],source_before=bef[0],after_attempts=aft,camera_sha256=hand["handoff_camera_sha256"]))
        cases[arm]=dict(verified_original_handoffs=len(handoffs),native_after_resamples=races)
    return cases

if __name__=="__main__":
    Path(sys.argv[2]).write_text(json.dumps(audit(Path(sys.argv[1])),indent=2)+"\n")
