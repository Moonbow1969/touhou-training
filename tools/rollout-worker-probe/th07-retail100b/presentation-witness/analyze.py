"""Match observed original playfield digests to independent, server-ordered Xvfb blits."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys

def readcsv(p):return list(csv.DictReader(p.read_text().splitlines()))

def inspect_arm(base,read_rows,verify_archive,words):
    native=base/"native"
    crc=verify_archive(native)
    assert (native/"guest-fixed.sealed").read_text().strip()=="guest,30,31,4"
    _,brackets=read_rows(native/"passive-witness.bin")
    by_tick={r["tick"]:r for r in brackets}
    stream=readcsv(base/"display/traffic.csv")
    digest_by_probe={int(r["client_seq"]):r for r in readcsv(base/"display/display-probes.csv")}
    by_blit={};by_digest=defaultdict(list);server_client=None
    ordered_blits=[];probed_ns={}
    last_blit=None;latencies=[];skipped_probes=0
    for r in stream:
        kind=int(r["kind"])
        if kind==2 and (r["width"],r["height"])==("640","512"):
            key=(int(r["client"]),int(r["window"]),int(r["source_segment_or_serial"]))
            if server_client is None:server_client=key
            assert key==server_client
            last_blit=int(r["client_seq"])
            if ordered_blits and last_blit<=ordered_blits[-1]:raise ValueError("Nonmonotonic rendering client")
            ordered_blits.append(last_blit)
        elif kind==1 and (r["width"],r["height"])==("384","448"):
            seq=int(r["client_seq"])
            probe=digest_by_probe.get(seq)
            if probe is None or last_blit is None:
                skipped_probes+=1;continue
            v=probe["playfield_sha256"]
            assert last_blit not in by_blit or by_blit[last_blit]==v
            by_blit[last_blit]=v
            by_digest[v].append(last_blit)
            probed_ns[last_blit]=(int(probe["begin_ns"])+int(probe["end_ns"]))//2
            latencies.append((int(probe["end_ns"])-int(probe["begin_ns"]))/1e6)
    camera=(native/"guest-fixed-packets.bin").read_bytes()
    stage=(native/"practice-record-prefix.bin").read_bytes()
    assert len(camera)==31*13856 and len(stage)==44+4*249
    observed_slots={}
    for r in readcsv(native/"native-input.csv"):
        for t,f in [(int(r["tick"]),"record_slot"),(int(r["tick"])-1,"previous_slot")]:
            if t>=0:
                m=int(r[f])&247;assert observed_slots.setdefault(t,m)==m
    applied=[r for r in readcsv(native/"applied.csv") if int(r["camera_tick"])>=128]
    assert len(applied)==30
    slot_counts=[]
    samples=[]
    for i,a in enumerate(applied):
        t=128+4*i
        assert int(a["requested_word"])==words[i] and int(a["camera_tick"])==t
        slot_counts.append(sum(observed_slots.get(j)==words[i]==(struct.unpack_from("<H",stage,44+4*j)[0]&247)
                               for j in range(t+1,t+5)))
    for i in range(1,31):
        offset=i*13856;kind,seq,t,word,life,bomb,ns=struct.unpack_from("<6IQ",camera,offset)
        assert t==128+4*i and seq==31+i and kind==(4 if i==30 else 1)
        payload=camera[offset+32:offset+13856]
        sha=hashlib.sha256(payload[:10752]).hexdigest()
        w=by_tick[t]
        assert w["before"]==w["after"] and w["valid_native_pair"] and w["second_image_valid"]
        assert w["policy_camera_sha256"]==[hashlib.sha256(payload).hexdigest()]*2
        candidates=sorted(set(by_digest.get(sha,[])))
        samples.append(dict(t=t,gray=sha,source_client_sequences=candidates,
                            probe_midpoint_ms_from_policy_camera=[(probed_ns[c]-ns)/1e6 for c in candidates],
                            state=w["before"],full=w["full_frame_sha256"][0],
                            hud=hashlib.sha256(payload[10752:]).hexdigest()))
    start=int(applied[0]["resume_ns"])
    live_s=(by_tick[248]["first_ns"]-start)/1e9
    info=dict(native_exact_windows=slot_counts.count(4),native_exact_ticks=sum(slot_counts),CRC_journal=crc,
              graphics_client_drawable_segment=server_client,event_types=dict(Counter(r["kind"] for r in stream)),
              native_present_complete_notifications=sum(r["kind"]=="6" for r in stream),
              observed_framebuffer_writes=sum(r["kind"]=="2" for r in stream),probed_framebuffer_states=len(by_blit),
              unmatched_probe_events=skipped_probes,independent_request_ms_median=statistics.median(latencies),
              original_ticks=120,original_active_seconds=live_s,
              native_cameras_uniquely_assigned=sum(len(r["source_client_sequences"])==1 for r in samples),
              native_cameras_matching_one_or_more_displayed_digests=sum(bool(r["source_client_sequences"]) for r in samples))
    if set(ordered_blits)!=set(by_blit) or len(ordered_blits)!=len(digest_by_probe):
        raise ValueError("Framebuffer ordinal coverage is incomplete; preserve as technical")
    return info,samples,by_blit,ordered_blits

def score(raw,previous_raw,passive_source,target):
    sys.path.insert(0,str(passive_source))
    from record_proof import verify_archive
    from passive_receipts import read_rows
    tape=(previous_raw/"reference-words.bin").read_bytes()
    assert hashlib.sha256(tape).hexdigest()==json.loads((raw/"registration.json").read_bytes())["word_tape_sha256"]
    arms=[inspect_arm(raw/arm,read_rows,verify_archive,struct.unpack("<30H",tape)) for arm in ("display1","display2")]
    aaa,a,aswap,aorder=arms[0];bbb,b,bswap,border=arms[1]
    assert aaa["graphics_client_drawable_segment"]==bbb["graphics_client_drawable_segment"]
    # Start at the same absolute Wine-client request, which produced the same playfield.
    assert aorder[0]==border[0] and aswap[aorder[0]]==bswap[border[0]]
    detail=[]
    for va,vb in zip(a,b,strict=True):
        assert va["t"]==vb["t"]
        sa,sb=va["source_client_sequences"],vb["source_client_sequences"]
        ai,bi=[aorder.index(x) for x in sa],[border.index(x) for x in sb]
        def cross(own,other):return [(k,other[k]) for k in own if k in other]
        xa,xb=cross(sa,bswap),cross(sb,aswap)
        unique=len(sa)==len(sb)==1
        same_at_both_ordinals=unique and bool(xa and xb) and xa[0][1]==va["gray"] and xb[0][1]==vb["gray"]
        detail.append(dict(t=va["t"],camera_equal=va["gray"]==vb["gray"],full_equal=va["full"]==vb["full"],
            native_equal=va["state"]==vb["state"],hud_equal=va["hud"]==vb["hud"],
            gray_sha256=[va["gray"],vb["gray"]],client_sequences=[sa,sb],unique=unique,
            display_update_index_zero_based=[ai,bi],
            probe_midpoint_ms_from_policy_camera=[va["probe_midpoint_ms_from_policy_camera"],vb["probe_midpoint_ms_from_policy_camera"]],
            equal_rendered_content_at_both_display_indices=(unique and
                ai[0]<len(border) and bi[0]<len(aorder) and aswap[aorder[ai[0]]]==bswap[border[ai[0]]] and
                aswap[aorder[bi[0]]]==bswap[border[bi[0]]]),
            same_ordinal=(sa==sb if unique else None),both_ordinal_matches=same_at_both_ordinals,
            first_at_same_original_sequence_in_other=xa,second_at_same_original_sequence_in_other=xb))
    common=sorted(set(aswap)&set(bswap))
    # Only use the displayed range bound by the first and last native-camera matches in BOTH originals.
    ends=[[s['source_client_sequences'] for s in t] for t in (a,b)]
    if all(v[0] and v[-1] for v in ends):
        lo=max(min(v[0]) for v in ends);hi=min(max(v[-1]) for v in ends)
    else:
        lo=hi=None
    common_play=[k for k in common if lo is not None and lo<=k<=hi]
    indices=[max(r[k][j]) for r in detail for k in ("display_update_index_zero_based",) for j in (0,1) if r[k][j]]
    last=max(indices)
    out=dict(arms=[aaa,bbb],camera_equal=sum(x["camera_equal"] for x in detail),native_equal=sum(x["native_equal"] for x in detail),
             hud_equal=sum(x["hud_equal"] for x in detail),divergent_unique_by_digest=sum(x["unique"] and not x["camera_equal"] for x in detail),
             different_camera_explained_by_different_framebuffer_write_with_crossmatching_pixels=sum(not x["camera_equal"] and x["same_ordinal"] is False and x["both_ordinal_matches"] for x in detail),
             different_camera_at_same_unique_framebuffer_write=sum(not x["camera_equal"] and x["same_ordinal"] is True for x in detail),
             clipped_common_original_sequence_range=[lo,hi],common_intermediate_blits=len(common_play),same_intermediate_playfields=sum(aswap[k]==bswap[k] for k in common_play),
             first_shared_original_blit_client_sequence=aorder[0],covered_display_updates_through_last_policy_image=last+1,
             crossrestore_matching_display_updates_through_last_policy_image=sum(aswap[aorder[i]]==bswap[border[i]] for i in range(last+1)),
             unequal_tick_images_explained_by_one_display_update=sum(not s["camera_equal"] and
               s["unique"] and s["equal_rendered_content_at_both_display_indices"] and
               abs(s["display_update_index_zero_based"][0][0]-s["display_update_index_zero_based"][1][0])==1 for s in detail),
             ending_common_client_sequence=[aorder[last],border[last]],
             per_native_tick=detail)
    target.write_text(json.dumps(out,indent=2)+"\n")
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("raw","previous_raw","passive_source","output"):p.add_argument(n,type=Path)
    z=p.parse_args();score(z.raw,z.previous_raw,z.passive_source,z.output)
