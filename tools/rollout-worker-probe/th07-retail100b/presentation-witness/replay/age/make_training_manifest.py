from pathlib import Path
import hashlib,json,sys
import numpy as np
from collections import Counter
w=Path(__file__).resolve().parent
sys.path.insert(0,str(w))
D,root=map(Path,sys.argv[1:3])
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    rows=[];pending=[]
    seven=read(root/"registration.json")
    cases=[("early",D/"th07-human-replay-display-age-greeny","age-calibration.json"),("mid",D/"th07-human-replay-display-age-mid-greeny","age-calibration.json")]
    for row in seven["frozen_arms"]:
        k=root/"raw"/str(row["id"])
        for win in ("early","mid"):cases.append((win,k,"age-"+win+".json"))
    for name,p,filename in cases:
        reg=read(p/"registration.json")
        if not (p/filename).is_file():
            if (p/"technical.json").is_file():rows.append(dict(window=name,source_id=reg["source_id"],author=reg["author"],unknown=read(p/"technical.json")))
            else:pending.append([reg["source_id"],name])
            continue
        doc=read(p/filename);first=132 if name=="early" else 2196
        valid=[r for r in doc["rows"] if r["available"]]
        allowed={r["tick"] for r in valid if all(r["read_age"][j]["available"] for j in (1,2))}
        targets=sorted(t for t in allowed if t>=first);history=sorted(t for t in targets if t-4 in allowed)
        pdir=p/"capture/raw"/("replay" if reg["source_id"]==1 else name)
        primary=[]
        for t in history:
            b=next(r for r in doc["rows"] if r["tick"]==t)
            a=next(r for r in doc["rows"] if r["tick"]==t-4)
            primary.append(dict(tick=t,next_native_words=b["next_four"],
                   legacy_sha256=[a["legacy_sha256"],b["legacy_sha256"]],
                   age1_ordinals=[a["read_age"][1]["ordinal"],b["read_age"][1]["ordinal"]],
                   age2_ordinals=[a["read_age"][2]["ordinal"],b["read_age"][2]["ordinal"]],
                   age1_sha256=[a["read_age"][1]["gray_sha256"],b["read_age"][1]["gray_sha256"]],
                   age2_sha256=[a["read_age"][2]["gray_sha256"],b["read_age"][2]["gray_sha256"]]))
        rows.append(dict(window=name,source_id=reg["source_id"],author=reg["author"],source_role=reg["source_role"],replay_sha256=reg["replay_sha256"],
                    prior_source_audit_sha256=reg["prior_audit_sha256"],registration_sha256=sha(p/"registration.json"),
                    main_deadline="earlier of legacy capture completion and last verified current-tick acquisition",
                    read_age_definition="same original input word clock as the verified image bracket; engine internal render tick unknown",
                    physical_dir=pdir.relative_to(D).as_posix(),legacy_gray_sha256=sha(pdir/"legacy-gray.bin"),native_ticks_sha256=sha(pdir/"native-ticks.csv"),
                    age_report=(p/filename).relative_to(D).as_posix(),age_report_sha256=sha(p/filename),raw_source_sha256=(p/"original-source.sha256").read_text().split()[0],
                    target_count=len(targets),history_count=len(history),targets=targets,eligible=primary,age0_diagnostic=doc["eligibility"]["read_age"]["windows_by_age"][0]))
    counts={n:dict(observed_windows=sum(s.get("target_count",0) for s in rows if s["window"]==n),histories=sum(s.get("history_count",0) for s in rows if s["window"]==n),unambiguous_age0=sum(s.get("age0_diagnostic",0) for s in rows if s["window"]==n)) for n in ("early","mid")}
    out=dict(role="matched_training_sources",game="original TH07 retail Normal Reimu A Stage 1",all_registered_authors=8,windows_per_author=2,training_inputs=["legacy","read_age_1","read_age_2"],no_test_sources=True,physical_outcome_missing_cases=[s for s in rows if "unknown" in s],
             complete=not pending,outstanding=pending,window_summary=counts,total_history_count=sum(s.get("history_count",0) for s in rows),sources=rows,
             repeated_source_note="Green Spell's two windows came from separate preregistered same-author playback calibrations. The other seven authors provided both windows from a single actual replay each. Each matched target and exact predecessor comes from one physical playback for all three regimes.")
    path=root/("three-regime-manifest.json" if not pending else "progress-matched.json")
    tmp=path.with_suffix(".pending");tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(path)
    print("remaining",len(pending),counts,"N",out["total_history_count"])
if __name__=="__main__":main()
