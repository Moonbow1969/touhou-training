"""Reproduce the first failed TH07 original seek from its small, immutable native evidence archive."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import tarfile
import zlib

import numpy as np


SHA="cdeea6da1342a117d5464405c9cd1d58e41d45918d1b52a744359282f6bbe859"
SEED=21769701


def require(value,message):
    if not value:
        raise ValueError(message)


def lines(data):
    return [json.loads(line) for line in data.splitlines()]


def audit(archive):
    require(hashlib.sha256(archive.read_bytes()).hexdigest()==SHA,"Original release bytes changed")
    with tarfile.open(archive) as t:
        def read(name):return t.extractfile(name).read()
        source=f"direction-{SEED}"
        derived=f"derived-direction-{SEED}"
        raw=read(source+"/source-evidence.tar.gz")
        source_sha=hashlib.sha256(raw).hexdigest()
        restores=lines(read(source+"/source-restore.jsonl"))
        selected=next(csv.DictReader(io.StringIO(read(source+"/selected-original.csv").decode())))
        pivot=json.loads(read(source+"/reference-pivot.json"))
        last_state=lines(read("derived-tools/verified-final-pause.jsonl"))[-1]
        failed=read(derived+"/seek.log").decode()
        partial=lines(read(derived+"/seek/decisions.ndjson"))
        restored=np.frombuffer(read(derived+"/seek/original-gray-hud.bin"),np.uint8).reshape(-1,13824)
    with tarfile.open(fileobj=io.BytesIO(raw)) as src:
        def read(name):return src.extractfile("source/"+name).read()
        packet=lines(read("decisions.ndjson"))
        frames=np.frombuffer(read("original-gray-hud.bin"),np.uint8).reshape(-1,13824)
        journal=read("native/events.bin")
        count=int(read("native/archive.sealed"))
        csvs=[read("native/"+n) for n in ("native-input.csv","applied.csv")]
        stage=read("native/record-stage1.bin")
        require(read("native/worker-exit.txt").strip()==b"0","Unsealed original source")
    i=0
    seq=0
    payload=[bytearray(),bytearray()]
    while i<len(journal):
        index,lane,n=struct.unpack_from("<III",journal,i)
        end=i+12+n
        require(index==seq and lane in (0,1) and n<=256 and
                struct.unpack_from("<I",journal,end)[0]==zlib.crc32(journal[i:end]),"Native archive CRC failed")
        payload[lane].extend(journal[i+12:end])
        i=end+4
        seq+=1
    require(seq==count and all(b.split(b"\n",1)[1]==p for b,p in zip(csvs,payload)),
            "Native source CSV and journal disagree")
    states,actions=[list(csv.DictReader(io.StringIO(x.decode()))) for x in csvs]
    original=np.frombuffer(stage,dtype="<u2",offset=44)[::2]&247
    observed={}
    for row in states:
        if not int(row["flags"])&4:
            continue
        tick=int(row["tick"])
        for d,field in ((0,"record_slot"),(1,"previous_slot")):
            if tick>=d:
                j=tick-d
                word=int(row[field])&247
                require(observed.setdefault(j,word)==word and original[j]==word,"Native current/previous input disagrees")
    apply={int(a["sequence"]):a for a in actions}
    matched_slots=0
    for r,nextrow in zip(packet[:-1],packet[1:]):
        a=apply[r["index"]]
        require(int(a["camera_tick"])==int(a["applied_tick"])==int(a["frozen_tick"])==r["tick"] and
                int(a["requested_word"])==r["requested"],"Source action or applied tick changed")
        lo,hi=r["tick"]+1,nextrow["tick"]
        require(all(observed.get(t)==r["requested"] for t in range(lo,hi+1)), "Source native word was missing")
        matched_slots+=hi-lo+1
    k=len(partial)
    require(len(restored)==k+1 and len(frames)==len(packet)-1 and
            np.array_equal(restored[:k],frames[:k]),"Wrong first divergence")
    for a,b in zip(partial,packet[:k]):
        require(all(a[f]==b[f] for f in ("kind","index","tick","word","bombs","spares","requested","unmodified_sample","camera_sha256")),
                "Logged prefix controls differ")
    tick=packet[k]["tick"]
    require(f"diverged before its intervention at t{tick}" in failed and packet[-1]["kind"]==2 and
            int(states[-1]["retry"])==1 and not last_state["status"]["running"],"Wrong endpoint or stopped clock")
    original_frame,restored_frame=frames[k],restored[k]
    difference=np.abs(original_frame.astype(np.int16)-restored_frame.astype(np.int16))
    mae=np.abs(frames[:,:10752].astype(np.int16)-restored_frame[:10752]).mean(1)
    nearest=np.argsort(mae)[:5]
    results=dict(role="TRAIN source technical exclusion",seed=SEED,original_release_sha256=SHA,source_archive_sha256=source_sha,
      source_actions=len(packet)-1,source_consumed_native_ticks=matched_slots,source_journal_records=seq,
      base_native_tick=int(selected["tick"]),base_stock=[int(selected["spares"]),int(selected["bombs"])],base_power=int(float(selected["power"])),
      base_stage_rng_header=int(selected["stage_rng"]),source_miss=pivot["reference_native_miss_counter_tick"],
      source_game_over=packet[-1]["tick"],target_intervention=pivot["tick"],identical_prefix_decisions=k,
      matching_new_images_after_cached_anchor=k-1,first_divergent_native_tick=tick,gray_different=int(np.count_nonzero(difference[:10752])),
      gray_total=10752,gray_max=int(difference[:10752].max()),gray_mean_abs=float(difference[:10752].mean()),
      hud_different=int(np.count_nonzero(difference[10752:])),hud_channel_count=3072,
      nearest_saved_reference=[dict(tick=packet[int(n)]["tick"],mean_absolute_error=float(mae[n])) for n in nearest],
      source_restore_ms=float(restores[0]["ms"]),physical_directional_suffixes=0,eligible_states=0,
      rejected_header_preserved=False,restored_native_journal_closed=False,vm_paused=not last_state["status"]["running"])
    return results,(original_frame[:10752].reshape(112,96),restored_frame[:10752].reshape(112,96),difference[:10752].reshape(112,96))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--figure",type=Path)
    args=p.parse_args()
    report,images=audit(args.archive)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    if args.figure:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(7.3,3.05),layout="constrained")
        for ax,frame,label,cmap in zip(axes,images,("Reference","Restored","Absolute difference"),("gray","gray","inferno")):
            ax.imshow(frame,vmin=0,vmax=255,cmap=cmap,interpolation="nearest")
            ax.set_title(label);ax.axis("off")
        fig.suptitle(f"TH07 original playfield, native tick {report['first_divergent_native_tick']}")
        fig.savefig(args.figure,dpi=160);plt.close(fig)
