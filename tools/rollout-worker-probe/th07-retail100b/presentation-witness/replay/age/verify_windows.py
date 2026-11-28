"""Test causal image availability by observed native read age and independent X server order."""
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np

def sha(b):return hashlib.sha256(b).hexdigest()
def table(p):return [{k:int(v) for k,v in r.items()} for r in csv.DictReader(p.open())]
def run(root,replay,prior,replay_modules,window=None):
    sys.path[:0]=[str(x) for x in replay_modules]
    from seal import source_info,direction
    raw=root/"capture/raw";reg=json.loads((root/"registration.json").read_bytes());audit=json.loads(prior.read_bytes())
    win=window or reg["paired_windows"][0]
    first=win["first"];prev=first-4;arm=first-12;p=raw/win["folder"]
    assert audit["role"]==reg["source_role"]=="train" and sha(replay.read_bytes())==reg["replay_sha256"]==audit["source_sha256"]
    assert sha(prior.read_bytes())==reg["prior_audit_sha256"]
    builds={n:d for d,n in map(str.split,(raw/"build.sha256").read_text().splitlines())}
    assert builds=={"th07.exe":reg["executable_sha256"],"th07.dat":reg["data_sha256"]}
    assert (p/"reader.exit").read_text().strip()==(p/"display.exit").read_text().strip()=="0"
    words,_,_=source_info(replay,1)
    nat={r["tick"]:r for r in table(p/"native-ticks.csv")}
    for t,r in nat.items():assert (r["stage"],r["flags"],r["word"],r["previous"],r["cursor"]-r["base"])==(1,12,words[t-1],words[t-2],44+4*t)
    leg={r["tick"]:r for r in table(p/"legacy.csv")};blob=(p/"legacy-gray.bin").read_bytes()
    assert len(blob)==10752*len(leg)
    gray={t:blob[i*10752:(i+1)*10752] for i,t in enumerate(leg)}
    for t,v in leg.items():assert (v["stage"],v["flags"],v["now"],v["previous"],v["cursor"]-v["base"])==(1,12,words[t-1],words[t-2],44+4*t)
    binding=table(p/"drawable-binding.csv")[0];ack=list(map(int,(p/"armed.ack").read_text().strip().split(",")))
    assert ack[:3]==[arm,int(words[arm-1]),int(words[arm-2])]
    blits=[];reads={};armed=False
    for r in table(p/"traffic.csv"):
        if r["client"]==binding["reader_client"] and r["kind"]==1 and r["window"]==binding["target"] and (r["width"],r["height"],r["client_seq"])==(2,1,ack[3]):armed=True
        if not armed:continue
        if r["kind"]==2 and r["width"]==640 and r["height"]>=480:
            assert (r["client"],r["window"],r["source_segment_or_serial"])==(binding["client"],binding["child"],binding["segment"])
            if not blits:assert r["client_seq"]==binding["first_request"]
            blits.append(r)
        if r["kind"]==1 and (r["window"],r["client"],r["width"],r["height"])==(binding["target"],binding["reader_client"],640,464):
            reads[r["client_seq"]]=(len(blits)-1,r)
    brackets=table(p/"native-brackets.csv");conservative_start={}
    for t,rec in leg.items():
        # The first confirmed native read completed before starting this physical image.
        conservative_start[t]=rec["begin_ns"]
    for rec in brackets:
        if rec["verified"]:
            t=rec["tick"];assert (rec["word"],rec["previous"],rec["stageclock"])==(words[t-1],words[t-2],t)
            conservative_start[t]=min(conservative_start.get(t,rec["end_ns"]),rec["end_ns"])
    lower=[];upper=[];events=[]
    for path in sorted(p.glob("slot-*.bin")):
        b=path.read_bytes();m=struct.unpack_from("<16I3Q",b);j=m[0]
        assert len(b)==13912 and m[1]==0 and int(path.stem.split("-")[1])==j
        wire=blits[j];idx,camera_read=reads[m[3]]
        assert idx==j and m[2]==wire["client_seq"]
        published=int(path.with_suffix(".published").read_text());assert m[16]<=m[17]<=m[18]<=published
        lower.append(m[16]-(camera_read["server_ms"]+1)*1000000);upper.append(m[17]-camera_read["server_ms"]*1000000)
        good=m[8]==m[13]==1 and m[4]==m[9] and m[5]==m[10]==1
        if good:
            assert (m[6],m[7],m[11],m[12])==(words[m[4]-1],words[m[4]-2],words[m[9]-1],words[m[9]-2])
        events.append(dict(ordinal=j,shm_request=m[2],server_ms=wire["server_ms"],callback_ns=wire["recv_ns"],read_request=m[3],read_server_ms=camera_read["server_ms"],
             image_read_begin_ns=m[16],image_read_end_ns=m[17],server_confirmed_ns=m[18],published_ns=published,
             verified_equal_read_tick=m[4] if good else None,before_tick=m[4],after_tick=m[9],before_word=m[6],after_word=m[11],
             previous_before=m[7],previous_after=m[12],gray_sha256=sha(b[88:10840])))
    off=[max(lower),min(upper)];time_calibrated=off[0]<=off[1]
    for e in events:
        proc_range=None;owner=[]
        if time_calibrated:
            proc_range=[off[0]+e["server_ms"]*1000000,off[1]+(e["server_ms"]+1)*1000000]
            # Correlation to observation memory is independent of the observer's delayed callback.
            owner=[t for t,v in nat.items() if t in conservative_start and conservative_start[t]<=proc_range[0] and proc_range[1]<=v["last_sample_begin_ns"]]
        assert len(owner)<=1
        e.update(x_server_native_tick=owner[0] if owner else None,x_server_monotonic_range_ns=proc_range,internal_render_tick=None)
    def pick(t,age,deadline,field):
        choices=[e for e in events if e[field]==t-age and e["verified_equal_read_tick"] is not None and e["published_ns"]<=deadline]
        if len(choices)!=1:return dict(available=False,reason="missing" if not choices else "multiple",qualified_ordinals=[e["ordinal"] for e in choices])
        c=choices[0];return dict(available=True,ordinal=c["ordinal"],gray_sha256=c["gray_sha256"],same_as_legacy=c["gray_sha256"]==sha(gray[t]))
    rows=[]
    for t in range(prev,win["last"]+1,4):
        if t not in leg or not all(s in nat for s in range(t,t+5)):
            rows.append(dict(tick=t,available=False));continue
        deadline=min(leg[t]["end_ns"],nat[t]["last_sample_begin_ns"])
        assert list(words[t:t+4])==[nat[k]["word"] for k in range(t+1,t+5)]
        rows.append(dict(tick=t,available=True,legacy_sha256=sha(gray[t]),legacy_end_ns=leg[t]["end_ns"],last_before_consume_ns=nat[t]["last_sample_begin_ns"],
               next_four=list(map(int,words[t:t+4])),read_age=[pick(t,a,deadline,"verified_equal_read_tick") for a in range(3)],
               processing_age=[pick(t,a,deadline,"x_server_native_tick") for a in range(3)],
               next_input_only=[pick(t,a,nat[t]["last_sample_begin_ns"],"verified_equal_read_tick") for a in range(3)]))
    eligibility={}
    for field in ("read_age","processing_age","next_input_only"):
        accepted=[{r["tick"] for r in rows if r.get("available") and r[field][a]["available"]} for a in range(3)]
        common=set.intersection(*accepted)
        eligibility[field]=dict(windows_by_age=[len(x-{prev}) for x in accepted],four_way_targets=sorted(common-{prev}),four_way_with_predecessor=sorted(t for t in common if t>prev and t-4 in common),
             four_way_individual_history=[len([t for t in a if t>prev and t-4 in a]) for a in accepted])
    eligible=[{r["tick"] for r in rows if r.get("available") and r["read_age"][age]["available"]} for age in (1,2)]
    three=set.intersection(*eligible)
    eligibility["primary_three_regimes"]=dict(common_targets=sorted(three-{prev}),common_histories=sorted(t for t in three if t>prev and t-4 in three))
    return dict(registration_sha256=sha((root/"registration.json").read_bytes()),source_role="train",distinct_human_replays=1,registered_targets=30,
        committed_images=len(events),first_last_ordinals=[events[0]["ordinal"],events[-1]["ordinal"]],server_time_calibrated=time_calibrated,
        original_getimage_offset_interval_ns=off,eligible_original_server_native_ticks=sum(e["x_server_native_tick"] is not None for e in events),
        native_sample_range=[min(nat),max(nat)],legacy_window_count=len(leg),eligibility=eligibility,rows=rows,events=events,
        limits="X server timestamp is request handling; source clock at camera bracket is separate. No client internal render tick is observed. A single replay is calibration, not independent gameplay or new optimizer data.")
if __name__=="__main__":
    args=list(map(Path,sys.argv[1:]))
    reg=json.loads((args[0]/"registration.json").read_bytes())
    windows=reg["paired_windows"]
    for win in windows:
        out=run(*args[:3],args[3:],win)
        name="age-calibration.json" if len(windows)==1 else "age-"+win["folder"]+".json"
        (args[0]/name).write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k not in ("rows","events")}))
