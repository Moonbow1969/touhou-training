"""Bind original Normal camera timelines to directly observed contact onsets."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import struct

import numpy as np

from scripts.fit_th07_focus_only import write
from scripts.score_th07_held_practice import load
from scripts.score_th07_ordinary_shadow import records
from scripts.th07_retail_fragment_intake import PARENT, require, sha


HORIZONS = (32,64)
FIELDS = ("word","previous","slot_event","lives","bombs","misses","state",
          "respawn_countdown","border","bomb_active","x","y")


def qualified_ticks(sidecar, raw_slots):
    seen = defaultdict(set)
    timing = []
    for row in records(sidecar):
        t = int(row["tick"])
        if not 0<t<len(raw_slots) or int(row["stageclock"])!=t:
            continue
        payload = tuple(float(row[key]) for key in FIELDS)
        if (int(row["word"]),int(row["slot_event"]))!=raw_slots[t] or int(row["previous"])!=raw_slots[t-1][0]:
            continue
        seen[t].add(payload)
        timing.append((int(row["end_ns"])-int(row["start_ns"]))/1000)
    unique = {t:dict(zip(FIELDS,next(iter(values)),strict=True)) for t,values in seen.items() if len(values)==1}
    return unique,len(seen)-len(unique),timing


def events(clock):
    contacts = []
    for tick,now in sorted(clock.items()):
        previous = clock.get(tick-1)
        if previous is None or previous["state"]!=0 or now["state"]!=2 or not int(now["slot_event"])&2:
            continue
        status = "unresolved"
        finish = None
        over = tick+33
        for j in range(tick+1,over):
            current = clock.get(j)
            if current is None:
                break
            prior = clock[j-1]
            flags = int(current["slot_event"])
            if flags&4 and current["misses"]==now["misses"]+1 and current["respawn_countdown"]==0:
                status,finish="committed_miss",j
                break
            if (flags&1 and current["bombs"]==prior["bombs"]-1 and current["misses"]==now["misses"]
                    and current["bomb_active"]==1 and prior["state"]==2):
                status,finish="deathbomb",j
                break
            if current["state"]!=2:
                break
        contacts.append(dict(contact_tick=tick,phase="Stage 1",disposition=status,subsequent_tick=finish,
                             delta=None if finish is None else finish-tick,
                             original_x=now["x"],original_y=now["y"],
                             original_countdown=now["respawn_countdown"],spares_at_contact=now["lives"],
                             bombs_at_contact=now["bombs"]))
    return contacts


def camera_labels(folder, clock, onsets):
    native = records(folder/"native-input.csv")
    times = np.array([int(row["ns"]) for row in native],dtype=np.int64)
    stage = np.array([int(row["stage"]) for row in native])
    native_tick = np.array([int(row["tick"]) for row in native])
    with np.load(folder/"policy-trace.npz",allow_pickle=False) as camera:
        declared = np.asarray(camera["native_tick"])
        timestamps = np.asarray(camera["camera_ns"])
    indices = np.searchsorted(times,timestamps,side="right")-1
    require(len(declared)==len(indices) and (indices>=0).all(), "Original camera chronology differs")
    hits = {event["contact_tick"] for event in onsets}
    rows = []
    for i in range(1,len(declared)):
        t = int(declared[i])
        j = indices[i]
        if stage[j]!=1 or native_tick[j]!=t or declared[i-1]!=t-4 or stage[indices[i-1]]!=1:
            continue
        sample = clock.get(t)
        if not sample or sample["state"]!=0 or sample["border"] or sample["bomb_active"]:
            continue
        labels = {}
        for horizon in HORIZONS:
            complete = all(k in clock for k in range(t,t+horizon+1))
            labels[f"contact_within_{horizon}"] = int(any(k in hits for k in range(t+1,t+horizon+1))) if complete else ""
        rows.append(dict(original_decision=i,native_tick=t,**labels))
    return rows


def work(case, plan_sha, lane, destination):
    transfer = load(case/"source-transfer.json")
    require(transfer["protocol_sha256"]==plan_sha and transfer["seed"]==lane["seed"],"Wrong original camera tape")
    for name,expect in transfer["member_sha256"].items():
        require(sha(case/name)==expect,"Original immutable artifact changed")
    disposition = load(case/"disposition.json")
    side = case/"contact-observer"
    bound = load(side/"sidecar-transfer.json")
    require(disposition["contact_sidecar_sha256"]==bound,"Original passive telemetry differs")
    for name,expect in bound.items():
        require(sha(side/name)==expect,"Original passive telemetry changed")
    result=dict(seed=lane["seed"],host=lane["host"],native_disposition=disposition["status"],
                source_transfer_sha256=sha(case/"source-transfer.json"),sidecar=bound)
    capture = side/"original-contact.csv"
    if disposition["status"]!="verified" or not capture.is_file() or "contact-sensor-exit.json" not in bound:
        return dict(result,contact_input_qualified=False,reason="missing exact original control or direct witness")
    if load(side/"contact-sensor-exit.json")["observer_exit"]!=0:
        return dict(result,contact_input_qualified=False,reason="passive source did not acknowledge clean stop")
    stage = (case/"record-stage1.bin").read_bytes()
    require(len(stage)>=48 and (len(stage)-44)%4==0,"Original replay stage word array is malformed")
    slots=list(struct.iter_unpack("<HH",stage[44:]))
    clock,conflicted,timing=qualified_ticks(capture,slots)
    onsets=events(clock)
    labels=camera_labels(case,clock,onsets)
    require(bool(clock) and bool(timing),"No signed original matching clocks")
    counts={str(n):dict(Counter(str(row[f"contact_within_{n}"]) or "unknown" for row in labels)) for n in HORIZONS}
    path=destination/f"contact-camera-labels-{lane['seed']}.csv"
    with path.open("x",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=["original_decision","native_tick",*(f"contact_within_{h}" for h in HORIZONS)])
        writer.writeheader()
        writer.writerows(labels)
    return dict(result,contact_input_qualified=True,exact_direct_native_ticks=len(clock),discarded_conflict_ticks=conflicted,
                direct_contact_events=onsets,camera_label_rows=len(labels),horizon_label_counts=counts,
                original_first_last_tick=[min(clock),max(clock)],
                measurement_cost_us={label:float(np.quantile(timing,q)) for label,q in (("median",.5),("p999",.999))},
                label_sha256=sha(path))


def run(study, registration, actor_sha256=PARENT):
    path=study/"protocol.json"
    require(sha(path)==registration,"Original TRAIN contact observation protocol changed")
    plan=load(path)
    require(plan["role"]=="train" and plan["actor_sha256"]==actor_sha256
            and all(row["sha256"]==actor_sha256 for row in plan["lanes"]),
            "Direct contact comparison requires the unchanged original actor")
    reports=[work(study/"raw"/f"{row['seed']}-parent",registration,row,study) for row in plan["lanes"]]
    final=dict(role="train",protocol_sha256=registration,parent_sha256=actor_sha256,originals=reports,
               confirmed_contacts=sum(len(x.get("direct_contact_events",[])) for x in reports),
               label_contract="Only the original native state transition is positive. A complete observed future native interval is required to claim a negative camera label.")
    write(study/"direct-contact-summary.json",final)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    cli.add_argument("registration")
    cli.add_argument("--actor-sha256",default=PARENT)
    run(**vars(cli.parse_args()))
