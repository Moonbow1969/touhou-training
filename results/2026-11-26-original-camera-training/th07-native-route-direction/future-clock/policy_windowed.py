"""Single-source closed-loop focus intervention under the original four-head model."""
import hashlib,json,os,struct,subprocess,sys,time
from pathlib import Path
import torch,numpy as np
from stock_gate import decode,validate
from route_contract import load_contract
from phase_clock import FirstStableClock
arm=sys.argv[1]
root=Path.cwd(); vm=root.parent
out=root/arm; out.mkdir()
def digest(r):return hashlib.sha256(r).hexdigest()
def write(path,o):path.write_text(json.dumps(o)+"\n")
torch.set_num_threads(1)
model=torch.jit.load("parent.ts",map_location="cpu").eval()
plan=json.loads((root/"registration.json").read_bytes())
assert digest((root/"parent.ts").read_bytes())==plan["pure_visual_parent_sha256"] and arm in ["prefix"]+plan["branch_order"]
spec=load_contract(plan,arm)
clock_selector=FirstStableClock(*plan["prospective_band"]) if arm=="prefix" else None
rng=torch.Generator().manual_seed(plan["seed"] if spec is None else spec["sampling_seed"])
fixed=None
if spec is not None and spec["kind"]=="fixed":
    source=root/spec["fixed_source"]
    if not (source/"complete").is_file():raise ValueError("natural arm is not complete")
    buf=(source/"decisions.ndjson").read_bytes()
    fixed={v["tick"]:v for v in map(json.loads,buf.splitlines())}
    write(out/"fixed-tape-source.json",dict(source=spec["fixed_source"],sha256=digest(buf)))
previous=None;expected=4;last_word=None;initial_misses=0;start=None
if arm!="prefix":
    snapshot=json.loads((root/"pivot.json").read_bytes());expected=start=snapshot["tick"]
    previous=torch.from_numpy(np.frombuffer((root/"prior-gray.bin").read_bytes(),np.uint8).copy()).reshape(112,96).float()/255
    (out/"initial-rng.bin").write_bytes(rng.get_state().numpy().tobytes())
(out/"ready").touch()
deadline=time.monotonic()+70
while not (out/"start").exists():
    if time.monotonic()>deadline:raise TimeoutError("host did not arm policy")
    time.sleep(.03)
cmd=["ssh","-T","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o",f"UserKnownHostsFile={vm/'guest-known-hosts'}","-i",str(vm/"management-key"),"-p",str(plan["guest_loopback_port"]),"ubuntu@127.0.0.1","sudo","-n","python3","-u","/tmp/focus-relay.py"]
with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc,(out/"decisions.ndjson").open("x",buffering=1) as log,(out/"cameras.bin").open("xb") as tape,torch.inference_mode():
    while True:
        hdr=proc.stdout.read(32)
        if len(hdr)!=32:raise EOFError("original native stream ended")
        kind,index,t,word,l,b,ns=struct.unpack("<6IQ",hdr)
        row=dict(kind=kind,index=index,tick=t,word=word,spares=l,bombs=b,ns=ns)
        if kind==4:
            p=proc.stdout.read(46272);assert len(p)==46272;tape.write(p);row.update(endpoint="censored-original-contact",phase_pair=decode(p[-184:]),camera_sha256=digest(p[:13824]),rgb_sha256=digest(p[13824:46080]),gui_pointer=struct.unpack_from("<I",p,46080)[0],message=struct.unpack_from("<i",p,46084)[0]);print(json.dumps(row),file=log);break
        if kind in (2,3,5):
            print(json.dumps(row),file=log);break
        p=proc.stdout.read(46272)
        if len(p)!=46272 or kind!=1:raise ValueError("incomplete field")
        ph=decode(p[-184:]); row.update(phase_pair=ph,camera_sha256=digest(p[:13824]),rgb_sha256=digest(p[13824:46080]),gui_pointer=struct.unpack_from("<I",p,46080)[0],message=struct.unpack_from("<i",p,46084)[0])
        tape.write(p)
        if t!=expected or (last_word is not None and word!=last_word):
            print(json.dumps(row),file=log);raise ValueError(f"native action/cadence t{t} expected{expected}")
        cur=torch.from_numpy(np.frombuffer(p[:10752],np.uint8).copy()).reshape(112,96).float()/255
        if previous is None:previous=cur
        if arm=="prefix" and index==0:assert (t,l,b,ph[1]["power"])==(4,2,3,0)
        if arm=="prefix":
            status=clock_selector.observe(row)
            if status in ("wait","anchor","no-anchor"):
                with (out/"candidate-eligibility.ndjson").open("a") as audit:
                    print(json.dumps(clock_selector.candidate_log[-1]),file=audit,flush=True)
            if status=="anchor":
                (root/"anchor-rgb.bin").write_bytes(p[13824:46080]);write(root/"pivot.json",row);(root/"prior-gray.bin").write_bytes((previous*255).round().byte().numpy().tobytes());(root/"presample-rng.bin").write_bytes(rng.get_state().numpy().tobytes())
                print(json.dumps(row),file=log);proc.stdin.write(struct.pack("<I",0x80000000));proc.stdin.flush();break
        if arm=="prefix" and status=="no-anchor":
            row["endpoint"]="no-anchor-cap";print(json.dumps(row),file=log);proc.stdin.write(struct.pack("<I",0x10000000));proc.stdin.flush();break
        if arm!="prefix" and t==start:
            assert all(row[k]==snapshot[k] for k in ("tick","word","spares","bombs","phase_pair","camera_sha256","rgb_sha256","gui_pointer","message"))
            initial_misses=ph[1]["misses"]
        phase=ph[1]
        if arm!="prefix" and (t>=start+160 or (phase["tick"]==t and (phase["misses"]>initial_misses))):
            row["endpoint"]="horizon" if t>=start+160 else ("miss" if phase["misses"]>initial_misses else "ID3")
            print(json.dumps(row),file=log);proc.stdin.write(struct.pack("<I",0x10000000));proc.stdin.flush();break
        heads=model(torch.stack((cur,(cur-previous).abs()))[None])
        action=[int(torch.multinomial(h.softmax(1),1,generator=rng)) for h in heads[:4]]
        move,focus,shoot,bomb=action
        if arm!="prefix":bomb=0
        if arm in plan["directions"] and t<start+16:move=plan["directions"][arm]
        mask=(16,0,32)[move//3]|(64,0,128)[move%3]|(focus*4)|shoot|(bomb*2)
        if fixed is not None:
            master=fixed
            if t not in master or "applied_mask" not in master[t]:
                row["endpoint"]="immutable-tape-ended";print(json.dumps(row),file=log);proc.stdin.write(struct.pack("<I",0x10000000));proc.stdin.flush();break
            mask=master[t]["applied_mask"]
        row.update(sampled=action,applied_mask=mask,sampling_seed=plan["seed"] if spec is None else spec["sampling_seed"])
        print(json.dumps(row),file=log);proc.stdin.write(struct.pack("<I",mask));proc.stdin.flush()
        previous=cur;expected=t+4;last_word=mask
    proc.stdin.close()
    if proc.wait(timeout=10):raise RuntimeError("relay not sealed")
(out/"complete").touch()
