"""Verify original-game source before the fork and test true natural-repeat parity."""
from pathlib import Path
import argparse,hashlib,io,json,tarfile,csv
import numpy as np
def load_trace(t,path):return [json.loads(row) for row in t.extractfile(path).read().splitlines()]
def run(path):
    case=json.loads((path/"original-result.json").read_bytes())
    reg=json.loads((path/"registration.json").read_bytes())
    human_control=reg["controller_seed"]
    with tarfile.open(path/"native-four-branches.tar.gz") as a:
        pre=load_trace(a,"prefix/decisions.ndjson")
        opening=pre[0]
        signs={}
        ratios={}
        for arm in case["branch_order"]:
            with tarfile.open(fileobj=io.BytesIO(a.extractfile(arm+"/raw.tgz").read())) as b:
                names={q.name.removeprefix("./"):q for q in b.getmembers()}
                if "practice-record-prefix.bin" not in names:
                    signs[arm]={"scope":"missing sealed native prefix"}
                    continue
                buf=b.extractfile(names["practice-record-prefix.bin"]).read()
                s=np.frombuffer(buf[44:],"<u2").reshape(-1,2)
                reads=csv.reader(io.StringIO(b.extractfile(names["native-input.csv"]).read().decode()))
                hdr=next(reads); native=[dict(zip(hdr,r)) for r in reads]
                counts=[bool(np.all(s[t+1:t+5,0]==q["applied_mask"])) and len(s[t+1:t+5])==4
                        for q in pre if "applied_mask" in q for t in [q["tick"]]]
                ranks={q.get("rank") for q in native};shots={q.get("shot") for q in native}
                signs[arm]=dict(attempted_source_prefix=len(counts),native_verified_windows=sum(counts),native_rank=sorted(ranks) if None not in ranks else None,
                                native_shot=sorted(shots) if None not in shots else None,raw_native_columns=hdr)
            rows=load_trace(a,arm+"/decisions.ndjson")
            ratios[arm]={r["tick"]:r for r in rows}
        if not all(k in ratios for k in ("learned-focus","repeat-learned-focus")):
            result=dict(reason="One natural duplicate was unavailable",scientific_focus_contrast_admission=False,source=signs)
        else:
            first,second=[ratios[k] for k in ("learned-focus","repeat-learned-focus")]
            intersect=sorted(set(first)&set(second)); keys=("camera_sha256","phase_pair","word","applied_mask")
            matches={k:sum(first[t].get(k)==second[t].get(k) for t in intersect) for k in keys}
            deviations={k:next((t for t in intersect if first[t].get(k)!=second[t].get(k)),None) for k in keys}
            jointly=case["all_physical_arms_admitted"] and all(len(intersect)==len(first)==len(second)==v for v in matches.values()) and all(x.get("attempted_source_prefix",-1)==x.get("native_verified_windows",-2) for x in signs.values())
            result=dict(ordinary_acquisition=case["seed"],parent_controller_seed=human_control,
                        start=dict(tick=opening["tick"],spares=opening["spares"],bombs=opening["bombs"],power=opening["phase_pair"][1]["power"]),
                        complete_prefix_proof_by_restored_arm=signs,ordinary_anchor_tick=case["initial_tick"],
                        duplicate_ticks_shared=len(intersect),duplicate_each_len=[len(first),len(second)],
                        duplicate_matches_by_field=matches,duplicate_first_mismatch_native_tick=deviations,
                        scientific_focus_contrast_admission=jointly,
                        scope="Strict causal interpretation requires the two unmodified natural continuations to match at every retained four-tick camera, native field and command, plus all four original raw inputs. Descriptive mechanical results retained otherwise.")
    (path/"ordinary-full-source-qualification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("case",type=Path);run(p.parse_args().case)
