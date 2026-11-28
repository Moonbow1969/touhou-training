"""Run the purely chronological reset selector on previously sealed fixed-clock TRAIN prefixes."""
import hashlib,json,sys,tarfile,unittest
from pathlib import Path
from phase_clock import FirstStableClock
from stock_gate import validate
def sha(b):return hashlib.sha256(b).hexdigest()
def historic(source,out):
    result=[]
    for seed in (21772123,21772127,21772131,21772133):
        d=source/str(seed);raw=d/"no-anchor-source.tgz"
        reg=json.loads((d/"registration.json").read_bytes()); old=json.loads((d/"disposition.json").read_bytes())
        assert old["archive_sha256"]==sha(raw.read_bytes())
        upper=reg["tick"]; lower=upper-160;one=FirstStableClock(lower,upper)
        with tarfile.open(raw) as f:tr=list(map(json.loads,f.extractfile("prefix/decisions.ndjson").read().splitlines()))
        snapshots=[row for row in tr if row["tick"] in range(lower,upper+1,4)]
        assert len(snapshots)==41
        exact=[]
        for row in snapshots:
            try:validate(row["phase_pair"],row);exact.append(row["tick"])
            except ValueError:pass
        for row in tr:
            decision=one.observe(row)
            if decision in ("anchor","no-anchor"):break
        assert one.selected_tick==(exact[0] if exact else None)
        assert [q["tick"] for q in one.candidate_log]==list(range(lower,(one.selected_tick or upper)+1,4))
        result.append({"source":seed,"source_sha256":old["archive_sha256"],"registered_old_tick":upper,"offline_hypothetical_band":[lower,upper],"candidate_read_count":len(one.candidate_log),"offline_first_stable":one.selected_tick,"all_confirmed_stable_in_retrospective_band":exact,"candidate_log":one.candidate_log,"actual_new_rollouts":0})
    out.write_text(json.dumps({"role":"Offline validation only. These four previous original runs do not gain a new physical snapshot or counterfactual labels.","predicate_sha256":sha(Path(__file__).with_name("stock_gate.py").read_bytes()),"selector_sha256":sha(Path(__file__).with_name("phase_clock.py").read_bytes()),"sources":result},indent=2)+"\n")
    print([(r['source'],r['offline_first_stable'],len(r['all_confirmed_stable_in_retrospective_band'])) for r in result])
def fixtures():
    def custom(pair,q):
        if q["tick"]!=16:raise ValueError("reject this test boundary")
    def row(t):return {"tick":t,"kind":1,"phase_pair":[{},{}],"gui_pointer":1,"message":-1,"spares":2,"bombs":3,"camera_sha256":"mock","rgb_sha256":"mock"}
    a=FirstStableClock(12,20,predicate=custom)
    assert [a.observe(row(t)) for t in (4,8,12,16)]==["before-band","before-band","wait","anchor"]
    try:a.observe(row(20));raise AssertionError("replacement")
    except ValueError:pass
    b=FirstStableClock(12,20,predicate=custom);b.observe(row(8))
    try:b.observe(row(16));raise AssertionError("missing candidate")
    except ValueError:pass
    c=FirstStableClock(4,8,predicate=custom)
    assert [c.observe(row(t)) for t in (4,8)]==["wait","no-anchor"]
if __name__=="__main__":
    fixtures();historic(Path(sys.argv[1]),Path(sys.argv[2]))
