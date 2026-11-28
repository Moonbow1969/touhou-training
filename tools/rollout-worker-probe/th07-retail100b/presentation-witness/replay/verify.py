"""Check native playback clocks, original word chronology, and both display observations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np

def digest(x):return hashlib.sha256(x).hexdigest()
def table(path):return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(path.open())]
def audit(root,raw,replay,prior,modules):
    sys.path[:0]=list(map(str,modules))
    from seal import source_info,direction
    from shadow_camera import take_shadow
    reg=json.loads((root/"registration.json").read_bytes())
    source=json.loads(prior.read_bytes())
    assert digest(prior.read_bytes())==reg["prior_audit_sha256"]
    assert source["role"]==reg["source_role"]=="train" and source["author"]==reg["author"]
    assert digest(replay.read_bytes())==reg["replay_sha256"]==source["source_sha256"]
    build={r.split()[1]:r.split()[0] for r in (raw/"build.sha256").read_text().splitlines()}
    assert build=={"th07.exe":reg["executable_sha256"],"th07.dat":reg["data_sha256"]}
    path=raw/"replay"
    assert (path/"reader.exit").read_text().strip()==(path/"display.exit").read_text().strip()=="0"
    words,_,_=source_info(replay,1)
    native={r["tick"]:r for r in table(path/"native-ticks.csv")}
    for t,r in native.items():
        assert (r["stage"],r["flags"],r["cursor"]-r["base"],r["word"],r["previous"])==(1,12,44+4*t,words[t-1],words[t-2])
        assert r["first_sample_begin_ns"]<=r["last_sample_begin_ns"] and r["samples"]>0
    samples=table(path/"legacy.csv")
    payload=(path/"legacy-gray.bin").read_bytes()
    assert len(payload)==len(samples)*10752 and all(a["tick"]<b["tick"] for a,b in zip(samples,samples[1:]))
    gray={r["tick"]:payload[i*10752:(i+1)*10752] for i,r in enumerate(samples)}
    legacy={r["tick"]:r for r in samples}
    for t,r in legacy.items():
        assert (r["now"],r["previous"],r["flags"],r["cursor"]-r["base"])==(words[t-1],words[t-2],12,44+4*t)
        assert r["begin_ns"]<=r["end_ns"]<=r["after_ns"]
    evidence=table(path/"drawable-binding.csv")[0]
    signature=digest((path/"drawable-binding.csv").read_bytes())
    arm=[int(x) for x in (path/"armed.ack").read_text().strip().split(",")]
    assert arm[:3]==[128,int(words[127]),int(words[126])]
    armed=False;ordinal=-1;wire={};last=None
    for row in table(path/"traffic.csv"):
        if row["kind"]==1 and row["client"]==evidence["reader_client"] and row["window"]==evidence["target"] and (row["width"],row["height"],row["client_seq"])==(2,1,arm[3]):armed=True
        if not armed:continue
        if row["kind"]==2 and row["width"]==640 and row["height"]>=480:
            assert (row["window"],row["client"],row["source_segment_or_serial"])==(evidence["child"],evidence["client"],evidence["segment"])
            ordinal+=1;last=row["client_seq"]
            if ordinal==0:assert last==evidence["first_request"]
        if row["kind"]==1 and row["client"]==evidence["reader_client"] and row["window"]==evidence["target"] and (row["width"],row["height"])==(640,464):
            wire[row["client_seq"]]=(ordinal,last)
    assert armed and ordinal>=0
    out=[]
    for t in range(reg["first"],reg["last"]+1,4):
        j=t-130
        result=dict(tick=t,ordinal=j,available=False)
        missing=[k for k in range(t,t+5) if k not in native]
        if missing or t not in gray:
            result.update(reason="missing direct native or same-tick ordinary camera",missing=missing);out.append(result);continue
        now=native[t]
        future=[native[k]["word"] for k in range(t+1,t+5)]
        assert future==list(words[t:t+4])
        onset=any((words[k]&2) and not(words[k-1]&2) for k in range(t,t+4))
        action=[int(direction(np.array([words[t]]))[0]),int(words[t]>>2&1),int(words[t]&1),int(onset)]
        deadline=now["last_sample_begin_ns"]
        result.update(ordinary_camera_sha256=digest(gray[t]),future_consumed_words=future,action=action,
                      current=now["word"],previous=now["previous"],before_next_input_deadline_ns=deadline,legacy_capture_end_ns=legacy[t]["end_ns"])
        options=dict(directory=path,native_tick=t,target_ordinal=j,previous_word=now["word"],ordinary_camera=gray[t],calibration_sha256=signature,verify_file_publication=True)
        check=take_shadow(**options,action_deadline_ns=deadline)
        result.update(shadow=check.receipt,available=check.receipt["available"])
        result["available_by_legacy_camera_end"]=take_shadow(**options,action_deadline_ns=legacy[t]["end_ns"]).receipt["available"]
        if (path/f"slot-{j:03d}.bin").exists():
            b=(path/f"slot-{j:03d}.bin").read_bytes();m=struct.unpack_from("<16I3Q",b)
            assert len(b)==13912 and m[:2]==(j,t) and wire[m[3]]==(j,m[2])
            result["committed_fenced_gray_sha256"]=digest(b[88:88+10752])
        if result["available"]:
            sh=check.receipt
            assert sh["source_word"]==words[sh["native_ticks_at_read"][1]-1] and sh["source_previous_word"]==words[sh["native_ticks_at_read"][1]-2]
        out.append(result)
    valid={r["tick"] for r in out if r["available"]}
    return dict(role="engineering",source_role="train",author=reg["author"],source_sha256=reg["replay_sha256"],native_verified_ticks=len(native),
        retained_originals=1,expected=len(out),legacy_native_cameras=len(samples),directly_labeled=sum("action" in r for r in out),available_before_next_input=len(valid),
        available_by_legacy_camera_end=sum(bool(r.get("available_by_legacy_camera_end")) for r in out),accepted_adjacent_history_targets=sorted(t for t in valid if t-4 in valid),
        exactly_identical_gray=sum(r["shadow"].get("same_as_ordinary",False) for r in out if r["available"]),
        begin_end=[min(native),max(native)],calibration=evidence,rows=out,no_gameplay_actor=True,no_optimizer_rows=True)
if __name__=="__main__":
    args=list(map(Path,sys.argv[1:]))
    report=audit(*args[:4],args[4:]);(args[0]/"independent.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:v for k,v in report.items() if k not in ("rows","calibration","accepted_adjacent_history_targets")})
