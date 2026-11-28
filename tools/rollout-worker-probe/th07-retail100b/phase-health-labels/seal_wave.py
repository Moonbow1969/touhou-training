"""Seal every preregistered playback, unmodified source transfer, and phase-change labels."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time
import zipfile

from hp_labels import PHASES, join_phase_hp, read, sha

def write(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8",newline="\n")
    tmp.replace(path)

def source_table(root):
    planning=read(root/"prospective-source-screen.json")
    table={row["seed"]:row for row in planning["originals"]}
    return [(s,table[s]) for s in planning["selected"]]

def qualify(root, seed, row):
    case=root/str(seed)
    original=root.parent/row["study"]/"raw"/f"{seed}-parent"
    primary=join_phase_hp(case,original)
    sensitivity=join_phase_hp(case,original,require_bonus_clock=True)
    assert sha(original/"source-transfer.json")==row["source_transfer_sha256"]==primary["source_transfer_sha256"]
    assert sha(case/"registration.json")==primary["registration_sha256"]
    assert primary["raw_phase_ticks"] > .65*row["terminal_tick"]
    assert primary["strict_original_match_rows"] > .60*row["terminal_tick"]
    assert primary["last_tick"] >= row["terminal_tick"]-2
    assert primary["phase_intervals"].get(PHASES[0],0)>0
    primary["measurement"]="Only two-sided native matches count. Missing ticks, helper subroutines without direct phase signatures, resets and source disagreements are unknown."
    write(case/"hp-events.json",primary)
    write(case/"capture-bonus-advance-sensitivity.json",sensitivity)
    return dict(seed=seed,source_transfer_sha256=row["source_transfer_sha256"],receipt=f"{seed}/hp-events.json",sha256=sha(case/"hp-events.json"))

def package(root, table):
    name=root/"th07-eight-root-parent-letty-hp-labels.zip"
    with zipfile.ZipFile(name,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for n in ("protocol.json","prospective-source-screen.json","qualified-hp-labels.json","summary.json"):
            z.write(root/n,n)
        for seed,row in table:
            case=root/str(seed)
            for n in ("hp-events.json","capture-bonus-advance-sensitivity.json","registration.json","source-custody.json","phase-source.tar.gz"):
                z.write(case/n,f"{seed}/"+n,compress_type=zipfile.ZIP_STORED if n.endswith("gz") else zipfile.ZIP_DEFLATED)
            original=root.parent/row["study"]/"raw"/f"{seed}-parent"
            reg=read(case/"registration.json")
            for n in [*reg["original_sha256"],*["contact-observer/"+n for n in reg["source_sidecar"]]]:
                z.write(original/n,f"{seed}/ordinary/"+n)
        for n in ["hp_labels.py","phase_signature.py","phase-reader.c","passive_onset.c","snapshot_exact.h","test_hp_clock.py","seal_wave.py"]:
            z.write(Path(__file__).parent/n,"analysis/"+n)
    with zipfile.ZipFile(name) as z:
        assert z.testzip() is None
    write(root/"archive.json",dict(asset=name.name,bytes=name.stat().st_size,sha256=sha(name)))

def run(root,wait):
    table=source_table(root)
    completed={}
    waited=time.monotonic()
    while len(completed)<len(table):
        for seed,row in table:
            if seed in completed or not (root/str(seed)/"source-custody.json").is_file():continue
            completed[seed]=qualify(root,seed,row)
            print(seed,len(read(root/completed[seed]["receipt"])["events"]),flush=True)
        if len(completed)==len(table):break
        if not wait:return
        if time.monotonic()-waited>1450:raise TimeoutError("Waiting for selected physical sources")
        time.sleep(3)
    rows=[completed[s] for s,_ in table]
    write(root/"qualified-hp-labels.json",dict(schema="th07-native-phase-damage-v1",role="train",originals=rows,physical_roster_sha256=sha(root/"protocol.json"),source_screen_sha256=sha(root/"prospective-source-screen.json"),join_sha256=sha(Path(__file__).parent/"hp_labels.py")))
    reports=[read(root/r["receipt"]) for r in rows]
    summary=[]
    for (seed,row),report in zip(table,reports):
        summary.append(dict(seed=seed,origin_host=row["origin_host"],replay_host=read(root/str(seed)/"registration.json")["host"],original_terminal_tick=row["terminal_tick"],source_matched_rows=report["strict_original_match_rows"],raw_rows=report["raw_phase_ticks"],qualified_intervals=report["phase_intervals"],first_attested=report["entry"],hp_removed=report["native_hp_removed"],positive_hp_ticks=len(report["events"]),capture_bonus_advance_only_hp=read(root/str(seed)/"capture-bonus-advance-sensitivity.json")["native_hp_removed"]))
    write(root/"summary.json",dict(population="Eight selected from ten of 21 admitted root A6 TRAIN originals with a positive Letty camera glyph. Four original hosts are represented. An interval without admissible proof provides no target.",cases=summary,raw_rows=sum(r["raw_phase_ticks"] for r in reports),direct_source_matched_rows=sum(r["strict_original_match_rows"] for r in reports),positive_hp_ticks=sum(len(r["events"]) for r in reports),phase_hp_removed={p:sum(r["native_hp_removed"].get(p,0) for r in reports) for p in PHASES},manifest_sha256=sha(root/"qualified-hp-labels.json")))
    print("FINAL",sha(root/"qualified-hp-labels.json"),flush=True)
    package(root,table)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--wait",action="store_true")
    a=parser.parse_args();run(a.root,a.wait)

