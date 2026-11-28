"""Verify the unselected original camera, the prospectively selected camera and native key custody."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys

def sha(buf):return hashlib.sha256(buf).hexdigest()
def rows(p):return list(csv.DictReader(p.read_text().splitlines()))
def one(raw,arm,tape,verify_archive,read_witness):
    root=raw/arm;d=root/"display";n=root/"native"
    hand=[json.loads(x) for x in (d/"handoff.ndjson").read_text().splitlines()]
    status=(root/"relay.status").read_text().strip()
    log=(root/"relay.log").read_text()
    traffic=rows(d/"traffic.csv")
    same_tick_seen={}
    blits=[]
    ack_file=d/"armed.ack"
    ack=[int(x) for x in ack_file.read_text().strip().split(",")] if ack_file.is_file() else None
    armed=False
    for b in traffic:
        kind=int(b["kind"])
        if ack and kind==1 and (b["width"],b["height"])==("2","1") and int(b["client_seq"])==ack[3]:
            if armed:raise ValueError("Repeated server-side arm marker")
            armed=True
        if not armed:continue
        if kind==2 and b["width"]=="640" and b["height"]=="512":
            assert (b["client"],b["window"],b["source_segment_or_serial"])==("12582912","12582995","12582998")
            blits.append(int(b["client_seq"]))
        if kind==1 and b["width"]=="640" and b["height"]=="464":
            assert b["window"]=="14680067" and blits
            same_tick_seen[int(b["client_seq"])]=(len(blits)-1,blits[-1])
    first_sequence=blits[0] if blits else None
    if hand:
        assert armed and ack[:2]==[128,hand[0]["old_word"]] and hand[0]["armed_ack"]==ack and ack[-1]<=hand[0]["forward_ns"]
    accepted=[]
    for r in hand:
        if r["t"]==128:continue
        j=r["t"]-130
        assert r["ordinal"]==j and j%4==2
        buf=(d/f"slot-{j:03d}.bin").read_bytes()
        m=struct.unpack_from("<16I3Q",buf)
        assert len(buf)==13912 and (m[0],m[1],m[2],m[3])==(j,r["t"],r["render_request"],r["read_request"])
        assert same_tick_seen[m[3]]==(j,m[2]) and blits[j]==m[2]
        assert m[16]<=m[17]<=m[18]<=r["forward_ns"]
        assert (m[4],m[5],m[8],m[9],m[10],m[13])==(r["source_tick_before"],1,1,r["source_tick_after"],1,1)
        assert r["t"]-2<=m[4]<=m[9]<=r["t"] and sha(buf[88:])==r["handoff_camera_sha256"]
        assert (m[11],m[12])==(r["source_word"],r["source_previous"])
        accepted.append(r)
    out=dict(technical_log=log.strip().splitlines()[-1:] if log.strip() else [],status=status,signed_handoffs=len(accepted),
             first_qualifying_postarm_wine_sequence=first_sequence,verified_native_arm_ack=ack,
             original_native_cutoff_verified=False,original_observed_player_states=[],native_source_age_ticks={},
             scope="partial unclosed native ledger" if status!="completed" else "complete")
    # An unconsumed or unsealed terminal fragment remains partially observed.
    if not (n/"guest-fixed.sealed").is_file():
        out["published_source_slots"]=[int(p.stem.split("-")[1]) for p in sorted(d.glob("slot-*.bin"))]
        if accepted:
            dur=[(r["forward_ns"]-r["native_packet_received_ns"])/1e6 for r in accepted]
            out.update(first_accepted_tick=accepted[0]["t"],last_accepted_tick=accepted[-1]["t"],
                       native_source_age_ticks=dict(Counter(str(r["t"]-r["source_tick_after"]) for r in accepted)),
                       max_packet_receive_to_forward_ms=max(dur),median_packet_receive_to_forward_ms=statistics.median(dur),
                       wait_for_future_commit_count=sum(r["causal_ready_ns"]>r["native_packet_received_ns"] for r in accepted))
        return out,accepted
    assert (n/"guest-fixed.sealed").read_text().strip()=="relay,30,31,4" and len(accepted)==30 and len(hand)==31
    out["journal"]=verify_archive(n)
    _,witness=read_witness(n/"passive-witness.bin")
    native_by_tick={w["tick"]:w for w in witness}
    actual=rows(n/"applied.csv")
    actor=[a for a in actual if int(a["camera_tick"])>=128]
    rawbytes=(n/"guest-fixed-packets.bin").read_bytes()
    store=(n/"practice-record-prefix.bin").read_bytes()
    assert len(store)==44+4*249
    slots={}
    for h in rows(n/"native-input.csv"):
        for t,key in [(int(h["tick"]),"record_slot"),(int(h["tick"])-1,"previous_slot")]:
            v=int(h[key])&247;assert slots.setdefault(t,v)==v
    exact=0;times=[];age=Counter();wait=[];wire=[]
    for i,r in enumerate(hand):
        t=r["t"];assert t==128+4*i
        origin=rawbytes[13856*i+32:13856*(i+1)]
        assert sha(origin)==r["actual_raw_camera_sha256"]==native_by_tick[t]["policy_camera_sha256"][0]
        if i:
            age[str(t-r["source_tick_after"])]+=1
            assert (r["source_word"]&247)==slots[r["source_tick_after"]]
            assert (r["source_previous"]&247)==slots[r["source_tick_after"]-1]
            assert native_by_tick[t]["valid_native_pair"] and native_by_tick[t]["same_native_fields"]
            out["original_observed_player_states"].append(native_by_tick[t]["before"])
        if i==30:continue
        a=actor[i];mask=tape[i];assert r["requested_word"]==int(a["requested_word"])==mask
        assert int(a["camera_tick"])==int(a["applied_tick"])==t and r["forward_ns"]<=int(a["apply_ns"])
        if i:
            times.append((int(a["apply_ns"])-int(a["freeze_start_ns"]))/1e6)
            wait.append((r["forward_ns"]-r["native_packet_received_ns"])/1e6)
            wire.append(max(0,r["causal_ready_ns"]-r["native_packet_received_ns"])/1e6)
        exact+=sum(mask==slots[k]==(struct.unpack_from("<H",store,44+4*k)[0]&247) for k in range(t+1,t+5))
    out.update(exact_slots=exact,original_native_cutoff_verified=True,native_source_age_ticks=dict(age),
               median_fresh_freeze_to_apply_ms=statistics.median(times),
               max_fresh_freeze_to_apply_ms=max(times),
               packet_receive_to_forward_ms=wait,median_packet_receive_to_forward_ms=statistics.median(wait),
               max_packet_receive_to_forward_ms=max(wait),wait_for_future_commit_count=sum(v>0 for v in wire),
               max_causal_slot_commit_wait_ms=max(wire),first_accepted_tick=hand[1]["t"],last_accepted_tick=hand[-1]["t"],
               original_active_seconds=(hand[-1]["captured_ns"]-int(actor[0]["resume_ns"]))/1e9)
    return out,accepted

def main(raw,tape_path,sources,output):
    sys.path.insert(0,str(sources))
    from record_proof import verify_archive
    from passive_receipts import read_rows
    tape=tape_path.read_bytes();assert sha(tape)==json.loads((raw/"registration.json").read_bytes())["word_tape_sha256"]
    arms=[one(raw,a,struct.unpack("<30H",tape),verify_archive,read_rows) for a in ("fence1","fence2")]
    x,y=arms;one_by_tick={r["t"]:r for r in x[1]};two_by_tick={r["t"]:r for r in y[1]}
    ticks=sorted(set(one_by_tick)&set(two_by_tick));equal_handoff=[];equal_original=[]
    for t in ticks:
        r=one_by_tick[t];s=two_by_tick[t]
        equal_handoff.append(r["handoff_camera_sha256"]==s["handoff_camera_sha256"])
        equal_original.append(r["actual_raw_camera_sha256"]==s["actual_raw_camera_sha256"])
    out=dict(results=[x[0],y[0]],matched_ticks=ticks,matched_original_raw_cameras=sum(equal_original),
             matched_preselected_stage_and_HUD_cameras=sum(equal_handoff),preset_tape_controls=True,
             independent_complete_sources=sum(bool(a[0]["original_native_cutoff_verified"]) for a in arms),
             forward_training_or_held_rows=0)
    output.write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    main(*[Path(x) for x in sys.argv[1:]])
