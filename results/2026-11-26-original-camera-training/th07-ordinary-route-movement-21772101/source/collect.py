"""Transfer the one registered fresh engineering source and verify actual four-tick receipt."""
import csv,hashlib,io,json,tarfile,time,shlex
from pathlib import Path
import numpy as np
from prepare import w,repo,out,remote,reg,dump

case=(w/"vm.private.txt").read_text().strip()
r=case+"/focus"
def sh(cmd):return remote("cd "+r+" && "+cmd)
def sha(b):return hashlib.sha256(b).hexdigest()
deadline=time.monotonic()+1000
while not sh("test -e final-qmp.jsonl && echo sealed || true").strip():
    if time.monotonic()>deadline:raise TimeoutError("Native run remains active beyond bounded monitoring")
    time.sleep(5)
remote("cd "+r+" && cat >reforward.py",(w/"reforward.py").read_bytes())
sh('export PYTHONPATH=$HOME/.local/share/toho-ml/distributed-ppo/venv/lib/python3.14/site-packages:/usr/lib/python3/dist-packages OMP_NUM_THREADS=1; taskset -c 26 $HOME/.local/share/toho-ml/distributed-ppo/venv/bin/python reforward.py >reforward.log 2>&1')
items="registration.json execution-binding.json binaries.sha256 engineering-menu.json controller.log controller.pid original-start-utc final-qmp.jsonl pivot.json prior-gray.bin presample-rng.bin policy-reforward.json prefix saved.jsonl physical-arms "+" ".join(reg["branch_order"])
archive=sh("tar czf /tmp/focus-21772101-receipts.tgz "+items+" && sha256sum /tmp/focus-21772101-receipts.tgz").decode().split()[0]
data=sh("cat /tmp/focus-21772101-receipts.tgz");assert sha(data)==archive
(out/"native-five-branches.tar.gz").write_bytes(data)
result={}
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    get=lambda name:t.extractfile(name).read()
    state=json.loads(get("pivot.json")); rf=json.loads(get("policy-reforward.json"))
    masks=(16,0,32); xs=(64,0,128)
    for arm in reg["branch_order"]:
        rows=[json.loads(s) for s in get(arm+"/decisions.ndjson").splitlines()]
        choices=[x for x in rows if "applied_mask" in x]
        end=rows[-1]
        packet=get(arm+"/cameras.bin")
        first=packet[:10752]
        branch=dict(records=len(rows),actions=len(choices),endpoint=end.get("endpoint"),last_native_tick=end.get("tick"),
                    worker=get(arm+"/disposition").decode().strip(),reforward=rf[arm],native_camera_source=sha(first))
        with tarfile.open(fileobj=io.BytesIO(get(arm+"/raw.tgz"))) as native:
            members={m.name.removeprefix("./"):m for m in native.getmembers()}
            ng=lambda k:native.extractfile(members[k]).read()
            rec=ng("practice-record-prefix.bin") if "practice-record-prefix.bin" in members else b""
            record=np.frombuffer(rec[44:],"<u2").reshape(-1,2) if rec else None
            matched=[]
            for obs in choices:
                tick,word=obs["tick"],obs["applied_mask"]
                if record is None or len(record)<tick+5:matched.append(False)
                else: matched.append(bool(np.all(record[tick+1:tick+5,0]==word)))
            branch["exact_native_windows"]=sum(matched);branch["unproved_windows"]=len(matched)-sum(matched)
            branch["true_focus_on_actions"]=sum(bool(x["applied_mask"]&4) for x in choices)
            branch["first_reobserved_pixels_equal"]=("restored-original-gray.bin" in members and ng("restored-original-gray.bin")==first)
            branch["worker_exit"]=ng("worker-exit.txt").decode().strip() if "worker-exit.txt" in members else None
            branch["native_stage_record_sha256"]=sha(rec) if rec else None
            health=np.loadtxt(io.BytesIO(ng("health.csv")),delimiter=",",ndmin=2,dtype=np.int64)
            active=health[health[:,1]!=0]
            branch["passive_restored_rgb_exact"]=("restored-original-rgb.bin" in members and ng("restored-original-rgb.bin")==packet[13824:46080])
            branch["boss_health"]={} if not len(active) else {"first":int(active[0,2]),"last":int(active[-1,2]),"max_hp_at_anchor":int(active[0,3]),"first_elapsed":int(active[0,4]),"last_elapsed":int(active[-1,4]),"different_entity_count":len(np.unique(active[:,1]))}
            branch["last_native_state"]={k:end["phase_pair"][1][k] for k in ("lives","bombs","misses","power","boss_sub","active","spell_index","x_bits","y_bits")} if "phase_pair" in end else None
            timings=ng("observer-distribution.csv").decode().splitlines() if "observer-distribution.csv" in members else []
            branch["native_reader_timing"]=list(csv.DictReader(timings))[0] if timings else None
            branch["admitted"]=bool(choices and end.get("endpoint") and all(matched) and branch["first_reobserved_pixels_equal"] and branch["passive_restored_rgb_exact"] and branch["worker_exit"]=="0"
             and rf[arm]["decisions"]==rf[arm]["sampled_four_heads_reproduced"]==rf[arm]["issued_native_words_reproduced"]==len(choices)
             and rows[0]["camera_sha256"]==state["camera_sha256"] and rows[0]["phase_pair"]==state["phase_pair"])
        result[arm]=branch
    report=dict(seed=reg["seed"],role=reg["role"],route="Original ordinary Game Start Normal Reimu A, cold licensed retail, no practice tool activated",source_count=1,controller_seed=reg["controller_seed"],archive_sha256=archive,
        initial_tick=state["tick"],initial_resources=[state["spares"],state["bombs"],state["phase_pair"][1]["power"]],initial_phase=state["phase_pair"][1],
        branch_order=reg["branch_order"],branches=result,all_physical_arms_admitted=all(v["admitted"] for v in result.values()),save=[json.loads(s) for s in get("saved.jsonl").splitlines()],
        final_paused=[json.loads(s) for s in get("final-qmp.jsonl").splitlines()][-1]["status"],empirical_scope="One independent original game, one shared snapshot: descriptive mechanism only.")
    dump(out/"original-result.json",report)
    print(json.dumps(report),flush=True)
