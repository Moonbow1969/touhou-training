"""Assess closed no-anchor sources with native action/stock receipts when available."""
import csv,io,tarfile,hashlib,json,sys
from pathlib import Path
import numpy as np
def run(d):
    p=d/"no-anchor-source.tgz"
    existing=json.loads((d/"no-anchor.json").read_bytes())
    with tarfile.open(p) as a:
        ls=a.getnames()
        tr=[json.loads(q) for q in a.extractfile("prefix/decisions.ndjson").read().splitlines()]
        file1=next((n for n in ls if n=="prefix/raw.tgz"),None)
        summary={"seed":int(d.name),"disposition":existing.get("reason") or existing.get("disposition"),"original_container_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                 "sampled_actions":sum("applied_mask" in t for t in tr),"endpoint":tr[-1] if tr else None}
        if file1:
            with tarfile.open(fileobj=io.BytesIO(a.extractfile(file1).read())) as b:
                names={m.name.removeprefix("./"):m for m in b.getmembers()}
                if "native-input.csv" in names:
                    native=list(csv.DictReader(io.StringIO(b.extractfile(names["native-input.csv"]).read().decode())))
                    if native:
                        summary.update(first_native=native[0],last_native=native[-1])
                if "record-stage1.bin" in names:
                    raw=b.extractfile(names["record-stage1.bin"]).read()
                    replay=np.frombuffer(raw[44:],"<u2").reshape(-1,2)
                    data=[q for q in tr if "applied_mask" in q]
                    windows=[bool(np.all(replay[q["tick"]+1:q["tick"]+5,0]==q["applied_mask"])) for q in data if len(replay)>=q["tick"]+5]
                    summary.update(whole_native_windows=len(windows),exact_native_windows=sum(windows),terminal_partial_windows=len(data)-len(windows),
                                   recorded_words=len(replay),recorded_sha256=hashlib.sha256(raw).hexdigest())
                if "health.csv" in names:
                    csvhp=b.extractfile(names["health.csv"]).read()
                    if csvhp:
                        h=np.loadtxt(io.BytesIO(csvhp),delimiter=",",ndmin=2)
                        summary.update(native_positive_boss_rows=int((h[:,1]!=0).sum()),max_sampled_native_tick=int(h[-1,0]))
                if "observer-distribution.csv" in names:
                    summary["native_read_timing"]=list(csv.DictReader(io.StringIO(b.extractfile(names["observer-distribution.csv"]).read().decode())))[0]
    (d/"ordinary-no-anchor-assessment.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(d.name,summary["sampled_actions"],summary.get("max_sampled_native_tick"),summary.get("exact_native_windows"))
if __name__=="__main__":run(Path(sys.argv[1]))
