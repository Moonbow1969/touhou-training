"""Rebuild continuous, causal ordinary-camera coverage from authenticated physical files."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import tarfile

import numpy as np

META=struct.Struct("<16I3Q")
MODES=("fixed_ordinal","read_age0","read_age1","read_age2")
DEADLINES=("before_inference_ns","action_send_monotonic_ns")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n",encoding="utf8")


def check(ok,msg):
    if not ok:raise ValueError(msg)


def rows(data):
    return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(io.StringIO(data.decode()))]


def score(study):
    protocol=read(study/"protocol.json")
    lane,=protocol["lanes"]
    p=study/"raw"/f"{lane['seed']}-parent"
    transfer=read(p/"source-transfer.json")
    check(transfer["protocol_sha256"]==digest((study/"protocol.json").read_bytes()),"registration")
    for n,h in transfer["member_sha256"].items():
        check(digest((p/n).read_bytes())==h,n)
    custody=read(p/"display-custody.json")
    package=p/"display-source.tar.gz"
    check(digest(package.read_bytes())==custody["display_source_sha256"],"source pack")
    display={}
    with tarfile.open(package,'r|gz') as archive:
        for member in archive:
            if member.isfile():
                display[member.name.removeprefix("./")]=archive.extractfile(member).read()
    check({n:digest(b) for n,b in display.items()}==custody["members"],"display members")
    receipt=read(p/"disposition.json")
    check(receipt["shadow_deadlines_sha256"]==digest(display["ordinary-action-deadlines.json"]),"deadline custody")
    deadlines=json.loads(display["ordinary-action-deadlines.json"])
    commands={c["native_tick"]:c for c in deadlines["commands"]}
    native=rows((p/"native-input.csv").read_bytes())
    by_tick={}
    for v in native:
        if v["stage"]==1 and v["tick"]==v["stageclock"] and not v["retry"] and v["word"]==v["record_slot"] and v["previous_word"]==v["previous_slot"]:
            pair=(v["word"],v["previous_word"])
            check(by_tick.setdefault(v["tick"],pair)==pair,"conflicting physical controls")
    applied={r["camera_tick"]:r for r in rows((p/"applied.csv").read_bytes())}
    with np.load(p/"policy-trace.npz",allow_pickle=False) as trace:
        gray={int(t):(i,int(ns),digest(frame.tobytes())) for i,(t,ns,frame) in enumerate(zip(trace["native_tick"],trace["camera_ns"],trace["frames"],strict=True))}
    binding,=rows(display["drawable-binding.csv"])
    seen=-1
    wire={}
    for event in rows(display["traffic.csv"]):
        if (event["kind"],event["window"],event["client"],event["source_segment_or_serial"])==(2,binding["child"],binding["client"],binding["segment"]) and event["width"]==640 and event["height"] in (480,512):
            if event["client_seq"]==binding["first_request"]:seen=0
            elif seen>=0:seen+=1
            render_seq=event["client_seq"]
        if seen>=0 and (event["kind"],event["window"],event["client"],event["width"],event["height"])==(1,binding["target"],binding["reader_client"],640,464):
            wire[(seen,event["client_seq"])]=render_seq
    slots={}
    tick_slots=defaultdict(list)
    dropped=Counter()
    for n,b in display.items():
        if not n.startswith("slot-") or not n.endswith(".bin"):continue
        check(len(b)==META.size+13824,"slot length")
        m=META.unpack_from(b)
        j,t,render,rseq=m[:4]
        check(n==f"slot-{j:03d}.bin" and t==130+j and wire.get((j,rseq))==render,"X server sequencing")
        before,after=m[4:9],m[9:14]
        pub=int(display[n[:-3]+"published"])
        check(m[16]<=m[17]<=m[18]<=pub,"published clock")
        if not before[4] or not after[4] or before[1]!=1 or after[1]!=1:
            dropped["unverified_clock"]+=1;continue
        if before[0]!=after[0]:
            dropped["read_spanned_native_ticks"]+=1;continue
        if any(by_tick.get(s[0])!=(s[2],s[3]) for s in (before,after)):
            dropped["missing_independent_words"]+=1;continue
        slots[j]=(before[0],pub,digest(b[META.size:META.size+10752]))
        tick_slots[before[0]].append(j)
    scored=[]
    summary={}
    leads=defaultdict(list)
    for deadline in DEADLINES:
        summary[deadline]={}
        for mode in MODES:
            counts=Counter()
            ages=Counter()
            for t in range(132,2529,4):
                info=dict(tick=t,deadline=deadline,mode=mode)
                if t not in commands:reason="no_original_decision"
                else:
                    c=commands[t]
                    i,cam,grayhash=gray[t]
                    a=applied[t]
                    check(c["packet_seq"]==i==a["sequence"] and grayhash==c["old_gray_sha256"] and by_tick[t][0]==c["current_word"] and a["requested_word"]==c["requested_mask"],"original actor binding")
                    check(cam<=c[DEADLINES[0]]<=c[DEADLINES[1]]<=a["apply_ns"],"actor causal clocks")
                    ids=[t-130] if mode=="fixed_ordinal" else tick_slots.get(t-int(mode[-1]),[])
                    choices=[j for j in ids if j in slots and 0<=t-slots[j][0]<=2]
                    timely=[j for j in choices if slots[j][1]<=c[deadline]]
                    if timely:
                        j=max(timely)
                        rt,pub,sh=slots[j]
                        lead=(c[deadline]-pub)/1e6
                        leads[(deadline,mode)].append(lead)
                        reason="paired"
                        info.update(ordinal=j,read_age=t-rt,lead_ms=lead,equal=grayhash==sh)
                        ages[t-rt]+=1
                        counts["gray_different"]+=int(grayhash!=sh)
                    else:reason="late_publication" if choices else "no_stable_native_slot"
                info["status"]=reason;counts[reason]+=1;scored.append(info)
            lat=leads[(deadline,mode)]
            summary[deadline][mode]=dict(counts=counts,read_age=ages,lead_ms_p10_p50_p90=np.round(np.quantile(lat,[.1,.5,.9]),3).tolist() if lat else None)
    save(study/"per-window.json",scored)
    endpoint=native[-1]
    verify=read(p/"verified.json") if (p/"verified.json").exists() else {}
    save(study/"continuous-result.json",dict(seed=lane["seed"],role=lane["role"],registered_windows=600,original_window_decisions=len(commands),
           actual_stage2=any(v["stage"]==2 for v in native),terminal_native=endpoint,initial_native=native[0],physical_status=receipt["status"],
           whole_credit={k:verify.get(k) for k in ("actions","last_tick","terminal_observed_tick","outcome","wall_seconds","passed","observer_p999_upper_ms")},
           first_last_registered_ticks=[min(commands),max(commands)] if commands else None,stable_clock_slots=len(slots),discarded_slot_reasons=dropped,
           certified_original_display_slots=sum(n.endswith(".bin") for n in display),physical_attempts=1,registered_windows_past_terminal=sum(t>endpoint["tick"] for t in range(132,2529,4)),probe_exit=deadlines["probe_exit"],metrics=summary,
           raw_bytes=custody["combined_raw_bytes"],per_window_sha256=digest((study/"per-window.json").read_bytes()),source_package_sha256=custody["display_source_sha256"],
           clock_interpretation="Native clock at read; internal rendering time unobserved. Before-inference measured immediately before original model forward.",
           deployment="Legacy camera alone controlled this ordinary original."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    score(cli.parse_args().study)
