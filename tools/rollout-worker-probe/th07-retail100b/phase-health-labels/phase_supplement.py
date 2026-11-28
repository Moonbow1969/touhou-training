"""Supplement sparse positive labels with raw observer coverage, timing, and native timeout proof."""
import argparse
import csv
import io
from pathlib import Path
import tarfile
from seal_wave import read, sha, source_table, write
from timeout_proof import inspect

def summarize(root):
    cases=[]
    for seed, row in source_table(root):
        case=root/str(seed)
        proof=read(case/"hp-events.json")
        original=root.parent/row["study"]/"raw"/f"{seed}-parent"
        result=inspect(case,original)
        with tarfile.open(case/"phase-source.tar.gz") as z:
            rs=list(csv.DictReader(io.TextIOWrapper(z.extractfile("replay/phase.csv"))))
        first,last=rs[0],rs[-1]
        elapsed=(int(last["post_ns"])-int(first["pre_ns"]))/1e9
        span=int(last["tick"])-int(first["tick"])
        timeout=result["first_nonspell_timer_expiry"]
        if timeout:
            entry=proof["entry"]["nonspell1_sub38"]["hp"]
            timeout.update(nonspell_entry_hp=entry,net_observed_before_timeout=entry-timeout["before_hp"],discrete_label_hp=proof["native_hp_removed"].get("nonspell1_sub38",0))
        cases.append(dict(seed=seed,host=read(case/"registration.json")["host"],cpus=read(case/"registration.json")["cpus"],observed_from_tick=int(first["tick"]),observed_until_tick=int(last["tick"]),monotonic_seconds=elapsed,measured_original_ticks_per_second=span/elapsed,missing_native_ticks_in_sample_span=span+1-len(rs),total_qualified_matched_native_rows=proof["strict_original_match_rows"],phase_timeout_proof=result))
    write(root/"transition-and-runtime.json",dict(originals=cases,hp_manifest_sha256=sha(root/"qualified-hp-labels.json"),notes="Rates span the monotonic bracket of the actual captured Stage 1 lifetime per original. They exclude menu, transport and reset time. Missing rows and ambiguous phases cannot supply positive training targets."))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    summarize(p.parse_args().root)

