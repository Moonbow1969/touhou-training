"""Score a bounded guest-local/host-relay comparison against original camera and native input ledgers."""
import itertools
import json
from pathlib import Path
import statistics
import struct
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"resample"))
from score_fence import one, rows, sha

def summarize(values):
    if not values:
        return None
    vals=sorted(values)
    return dict(n=len(vals),median=statistics.median(vals),p95=vals[(95*len(vals)+99)//100-1],maximum=vals[-1])

def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def report(raw,tape_path,source_dir):
    sys.path.insert(0,str(source_dir))
    from record_proof import verify_archive
    from passive_receipts import read_rows
    reg=json.loads((raw/"registration.json").read_bytes())
    tape=tape_path.read_bytes()
    assert sha(tape)==reg["word_tape_sha256"]
    labels=reg["arms"]; data={}; results={}
    for arm in labels:
        case=raw/arm
        res,received=one(raw,arm,struct.unpack("<30H",tape),verify_archive,read_rows)
        guest=load(case/"display/handoff.ndjson")
        history={r["t"]:r for r in received}
        data[arm]=history
        requested=[r for r in received if "requested_word" in r]
        applied=rows(case/"native/applied.csv")
        applied_by_tick={int(r["camera_tick"]):r for r in applied}
        terminal_after_frame=[r for r in requested if r["t"] in applied_by_tick]
        res["freeze_to_apply_ms"]=summarize([(int(applied_by_tick[r["t"]]["apply_ns"])-int(applied_by_tick[r["t"]]["freeze_start_ns"]))/1e6 for r in terminal_after_frame])
        res["guest_packet_to_forward_ms"]=summarize([(r["forward_ns"]-r["native_packet_received_ns"])/1e6 for r in requested])
        res["wait_for_camera_ms"]=summarize([max(0,(r["causal_ready_ns"]-r["native_packet_received_ns"])/1e6) for r in requested])
        res["native_worker_exit"]=int((case/"native/worker-exit.txt").read_text())
        native={int(n["tick"]):int(n["record_slot"])&247 for n in rows(case/"native/native-input.csv")}
        for n in rows(case/"native/native-input.csv"):
            t=int(n["tick"])-1; value=int(n["previous_slot"])&247
            assert native.setdefault(t,value)==value
        partial_good=partial_known=0
        for r in guest:
            if "requested_word" not in r:continue
            t=r["t"]
            a=applied_by_tick[t]
            assert int(a["applied_tick"])==t and int(a["requested_word"])==r["requested_word"]
            for j in range(t+1,t+5):
                if j in native:
                    partial_known+=1;partial_good+=native[j]==r["requested_word"]
        res["directly_seen_native_slots"]=[partial_good,partial_known]
        if arm.startswith("host"):
            host=load(case/"host.ndjson")
            assert len(host)==len(guest)
            for h,r in zip(host,guest):
                assert (h["index"],h["t"],h["camera_sha256"],h["word"])==(r["index"],r["t"],r.get("handoff_camera_sha256",r["actual_raw_camera_sha256"]),r.get("requested_word"))
                assert r["packet_to_host_ns"]<=r["host_reply_ns"]<=r["forward_ns"]
            res["host_round_trip_ms"]=summarize([(r["host_reply_ns"]-r["packet_to_host_ns"])/1e6 for r in requested])
            res["host_actual_received_packets"]=len(host)
        res.pop("original_observed_player_states",None)
        res.pop("packet_receive_to_forward_ms",None)
        results[arm]=res
    def compare(cohort):
        ticks=sorted(set.intersection(*(set(data[a]) for a in cohort)))
        return dict(arms=cohort,n=len(ticks),ticks=ticks,
                    exact_handoff=sum(len({data[a][t]["handoff_camera_sha256"] for a in cohort})==1 for t in ticks),
                    exact_ordinary=sum(len({data[a][t]["actual_raw_camera_sha256"] for a in cohort})==1 for t in ticks))
    complete=[a for a in labels if results[a]["original_native_cutoff_verified"]]
    return dict(independent_bases=1,attempted_physical_restores=len(labels),complete=complete,arms=results,pairs=[compare(c) for c in itertools.combinations(labels,2)],all=compare(labels),complete_only=compare(complete),training_rows=0)
if __name__=="__main__":
    raw,tape,src,dest=map(Path,sys.argv[1:])
    result=report(raw,tape,src)
    dest.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("complete","all","complete_only")}))
    for k,v in result["arms"].items(): print(k,v["directly_seen_native_slots"],v["guest_packet_to_forward_ms"],v["freeze_to_apply_ms"],v.get("host_round_trip_ms"),v.get("original_active_seconds"))

