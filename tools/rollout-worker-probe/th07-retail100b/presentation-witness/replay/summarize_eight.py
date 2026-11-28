from pathlib import Path
import csv,json,hashlib,sys,statistics
import numpy as np
here=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
proof,root=map(Path,sys.argv[1:3])
def main():
    studies=[proof]+[root/"raw"/str(r["id"]) for r in read(root/"registration.json")["frozen_arms"]]
    per=[];missing=[]
    for study in studies:
        reg=read(study/"registration.json")
        if not (study/"independent.json").exists():
            if (study/"technical.json").exists():
                per.append(dict(id=reg["source_id"],author=reg["author"],source_sha256=reg["replay_sha256"],technical=read(study/"technical.json")))
            else:missing.append(reg["source_id"])
            continue
        a=read(study/"independent.json");p=study/"capture/raw/replay"
        with (p/"legacy.csv").open() as fh:ticks=[int(r["tick"]) for r in csv.DictReader(fh)]
        pictures=dict(zip(ticks,np.fromfile(p/"legacy-gray.bin",np.uint8).reshape(-1,112,96)))
        metrics=[];age=[]
        for r in a["rows"]:
            if not r["available"]:continue
            t=r["tick"];v=np.frombuffer((p/f"slot-{r['ordinal']:03d}.bin").read_bytes(),np.uint8,count=10752,offset=88).reshape(112,96)
            delta=np.abs(v.astype(np.int16)-pictures[t])
            metrics.append((float(np.mean(delta)),float(np.mean(delta!=0)),(r["legacy_capture_end_ns"]-r["shadow"]["slot_published_ns"])/1e6))
            age.append(r["shadow"]["source_age_ticks"])
        archive=next(study.glob("original-*.tar.gz"))
        per.append(dict(id=reg["source_id"],author=reg["author"],host=reg["host"],source_sha256=reg["replay_sha256"],full_audit_sha256=sha(study/"independent.json"),physical_archive_sha256=sha(archive),
                        native_ticks=a["native_verified_ticks"],labeled=a["directly_labeled"],sampled=a["expected"],available=a["available_before_next_input"],available_by_legacy=a["available_by_legacy_camera_end"],
                        adjacent=len(a["accepted_adjacent_history_targets"]),identical=a["exactly_identical_gray"],ages={i:age.count(i) for i in set(age)},
                        median_mad_changed_fraction_ms_lead=np.median(metrics,axis=0).tolist() if metrics else None,archive_bytes=archive.stat().st_size))
    out=dict(finished=not missing,outstanding=missing,registered_authors=len(studies),single_pass_attempts=per,n_studies_with_paired_data=sum("available" in r for r in per),
             technical=len([v for v in per if "technical" in v]),totals={k:sum(int(v.get(k,0)) for v in per) for k in ("sampled","labeled","available","adjacent","identical","available_by_legacy","archive_bytes")},
             scope="First 30 registered Stage 1 four-tick windows of eight fixed TRAIN authors. Green Spell original previously qualified. These observations are clustered by author and contain no new original Game Start outcomes or optimizer rows.")
    field=root/("eight-author-proof.json" if not missing else "progress.json")
    tmp=field.with_suffix(".pending");tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(field)
    print("pending",missing,"registered",len(per),"technical",out["technical"],out["totals"])
if __name__=="__main__":main()
