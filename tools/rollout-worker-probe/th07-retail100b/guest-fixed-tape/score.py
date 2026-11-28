"""Recount original consumed native words and paired camera equality for case 21769802."""
import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import statistics
import struct
import sys

PACKET=struct.Struct("<6IQ")


def rows(p):
    return list(csv.DictReader(p.read_text().splitlines()))


def trial(role, area, masks, read_witness, verify_archive):
    root=area/role
    native=root/"native"
    seal=(native/"guest-fixed.sealed").read_text().strip().split(",")
    mode="guest" if role.startswith("local") else "relay"
    assert seal==[mode,"30","31","4"],seal
    journal=verify_archive(native)
    rejected,passive=read_witness(native/"passive-witness.bin")
    assert not rejected
    observed={r["tick"]:r for r in passive}
    camera_data=(native/"guest-fixed-packets.bin").read_bytes()
    assert len(camera_data)==31*(32+13824)
    cameras=[];states=[];full=[]
    for i in range(31):
        pos=i*(32+13824)
        kind,seq,tick,word,spares,bombs,ns=PACKET.unpack_from(camera_data,pos)
        assert (kind,seq,tick)==(4 if i==30 else 1,31+i,128+4*i)
        raw=camera_data[pos+32:pos+32+13824]
        fields=observed[tick]
        assert fields["first_ns"]==ns and fields["valid_native_pair"] and fields["same_native_fields"]
        assert fields["second_image_valid"] and fields["policy_camera_sha256"]==[hashlib.sha256(raw).hexdigest()]*2
        assert fields["before"]["word"]==word and fields["before"]["rank"]==1 and fields["before"]["continues"]==0
        assert (fields["before"]["lives"],fields["before"]["bombs"])==(spares,bombs)
        cameras.append(raw);states.append(fields["before"]);full.append(fields["full_frame_sha256"])
    ext=[json.loads(x) for x in (root/"external-receipts.jsonl").read_text().splitlines()]
    assert len(ext)==(1 if mode=="guest" else 31)
    assert all(r["camera_sha256"]==hashlib.sha256(cameras[i]).hexdigest() and
               r["tick"]==128+4*i for i,r in enumerate(ext))
    applied=[r for r in rows(native/"applied.csv") if int(r["camera_tick"])>=128]
    timer=rows(native/"guest-fixed-timing.csv")
    assert len(applied)==len(timer)==30
    slots={}
    for r in rows(native/"native-input.csv"):
        if int(r["stage"])!=1 or not int(r["flags"])&4 or int(r["retry"]):continue
        for t,col in ((int(r["tick"]),"record_slot"),(int(r["tick"])-1,"previous_slot")):
            m=int(r[col])&247
            if slots.setdefault(t,m)!=m:raise ValueError("Contradictory live native slots")
    store=(native/"practice-record-prefix.bin").read_bytes()
    assert len(store)==44+4*249
    slotcounts=[]
    latency=[];frozen=[];late=[]
    for i,(action,c,t) in enumerate(zip(masks,applied,timer,strict=True)):
        tick=128+4*i
        assert int(c["camera_tick"])==int(c["applied_tick"])==int(t["native_tick"])==tick
        assert int(c["requested_word"])==int(t["mask"])==action
        slotcounts.append(sum(slots.get(s)==action==(struct.unpack_from("<H",store,44+4*s)[0]&247)
                              for s in range(tick+1,tick+5)))
        if i:
            assert int(t["deadline_ns"])==int(c["freeze_start_ns"])+12000000
            latency.append((int(c["apply_ns"])-int(c["freeze_start_ns"]))/1e6)
            frozen.append((int(c["resume_ns"])-int(c["freeze_start_ns"]))/1e6)
            late.append(int(t["ready_ns"])>int(t["deadline_ns"]))
    start=float((area/(role+"-start.unixtime")).read_text())
    finish=float((area/(role+"-sealed.unixtime")).read_text())
    restore=json.loads((area/(role+"-restore.jsonl")).read_text().splitlines()[0])["ms"]/1000
    active_seconds=(observed[248]["first_ns"]-int(applied[0]["resume_ns"]))/1e9
    receipt=dict(role=role,remote_external_commands=1 if mode=="guest" else 30,
                 cached_start_native_tick=128,fresh_camera_count=30,playable_native_ticks=120,
                 full_exact_windows=slotcounts.count(4),exact_native_slots=sum(slotcounts),original_journal=journal,
                 independently_valid_native_boundaries=30,duplicate_full_reads_equal=sum(len(set(fs))==1 for fs in full[1:]),
                 end_stock_and_native_misses=[states[-1][k] for k in ("lives","bombs","misses")],
                 restore_seconds=restore,local_original_play_seconds=active_seconds,active_ticks_per_second=120/active_seconds,
                 release_to_external_seal_seconds=finish-start,
                 post_release_fresh_control_count=29,ready_after_12ms_count=sum(late),
                 freeze_to_applied_ms_median=statistics.median(latency),freeze_to_applied_ms_max=max(latency),
                 freeze_to_resumed_ms_median=statistics.median(frozen),applied_freeze_ms=latency)
    return receipt,cameras,states,full


def score(raw,registration,source,destination):
    sys.path.insert(0,str(source))
    from passive_receipts import read_rows
    from record_proof import verify_archive
    p=json.loads(registration.read_bytes())
    if (raw/"protocol.json").read_bytes()!=registration.read_bytes():
        raise ValueError("Expected the externally registered protocol to match the source archive")
    words=(raw/"reference-words.bin").read_bytes()
    assert hashlib.sha256(words).hexdigest()==p["known_tape_sha256"]
    masks=struct.unpack("<30H",words)
    results={}
    incomplete=[]
    for role in p["restore_order"]:
        if (raw/role/"native/guest-fixed.sealed").is_file():
            results[role]=trial(role,raw,masks,read_rows,verify_archive)
        else:
            incomplete.append(role)
    pairs={}
    for a,b in combinations(results,2):
        _,ca,sa,fa=results[a];_,cb,sb,fb=results[b]
        assert ca[0]==cb[0] and sa[0]==sb[0]
        pairs[a+"-"+b]=dict(fresh_exact_playfields=sum(x[:10752]==y[:10752] for x,y in zip(ca[1:],cb[1:])),
                             fresh_exact_HUDs=sum(x[10752:]==y[10752:] for x,y in zip(ca[1:],cb[1:])),
                             fresh_exact_full_primary_XImage=sum(x[0]==y[0] for x,y in zip(fa[1:],fb[1:])),
                             fresh_equal_all_observed_native_states=sum(x==y for x,y in zip(sa[1:],sb[1:])),
                             different_ticks=[132+4*i for i,(x,y) in enumerate(zip(ca[1:],cb[1:])) if x!=y])
    groups={}
    for mode in ("local","relay"):
        rs=[v for k,v in results.items() if k.startswith(mode)]
        if not rs:continue
        groups[mode]=dict(n_sealed=len(rs),complete_native_ticks=sum(r[0]["exact_native_slots"] for r in rs),
                          all_repeats_equal_fresh_playfields=(sum(len({r[1][i][:10752] for r in rs})==1 for i in range(1,31)) if len(rs)>1 else None),
                          median_local_original_seconds=statistics.median(r[0]["local_original_play_seconds"] for r in rs),
                          median_external_elapsed_seconds=statistics.median(r[0]["release_to_external_seal_seconds"] for r in rs),
                          median_freeze_to_applied_ms=statistics.median(x for r in rs for x in r[0]["applied_freeze_ms"]))
    multiplicity=[len({r[1][i] for r in results.values()}) for i in range(1,31)] if results else []
    out=dict(seed=p["seed"],new_originals=1,held=0,training=0,roles_missing_seal=incomplete,
             source_tape_sha256=p["known_tape_sha256"],result={k:v[0] for k,v in results.items()},
             groups=groups,pairwise=pairs,distinct_camera_counts_at_t132_to_t248=multiplicity,
             actual_renderer_presentation_identifier=None)
    destination.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return out

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","protocol","passive_sources","output"):cli.add_argument(name,type=Path)
    a=cli.parse_args();score(a.raw,a.protocol,a.passive_sources,a.output)
