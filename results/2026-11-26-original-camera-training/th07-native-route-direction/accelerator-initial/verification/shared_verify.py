import time,sys,subprocess,json
from pathlib import Path
from physical import expect,scoped,r
checker=r/"work/th07-route-scientific/verify_route.py"
pending={x['credit_id'] for x in expect}
while pending:
    for i,q in enumerate(expect):
        seed=q['credit_id'];_,_,_,_,d=scoped(i)
        if seed not in pending:continue
        if (d/"disposition.json").is_file():pending.remove(seed);continue
        if (d/"raw-closure.json").is_file():
            prog=subprocess.run([sys.executable,str(checker),str(d/'native-full-route.tgz'),str(d/'physical-native-check.json')],capture_output=True)
            (d/"shared-verifier.log").write_bytes(prog.stdout+prog.stderr)
            if not (d/'physical-native-check.json').is_file():print(seed,"shared validation incomplete",prog.stderr[-300:],flush=True)
            else:
                obj=json.loads((d/'physical-native-check.json').read_bytes())
                print(seed,obj.get("qualified"),len(obj.get("direction_preferences",[])),obj.get("issues"),flush=True)
            pending.remove(seed)
    if pending:time.sleep(4)
