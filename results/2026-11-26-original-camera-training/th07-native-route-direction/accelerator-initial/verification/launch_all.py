from pathlib import Path
import sys,shutil,json
import physical as task
common=task.r/"work/th07-route-scientific";sys.path.insert(0,str(common))
from route_contract import roster
from physical import scoped,sha,dump
names=("policy.py","reforward.py","route_contract.py")
task.preallocate()
for i,q in enumerate(task.expect):
    seed,tag,port,case,o=scoped(i)
    plan=roster(task.cohort,seed)
    plan.update(guest_loopback_port=port,physical_allocation_sha256=sha((task.outroot/"physical-allocation.json").read_bytes()),policy_code_sha256={n:sha((common/n).read_bytes()) for n in names})
    p=o/"registration.json"
    if p.exists():assert json.loads(p.read_bytes())==plan
    else:dump(p,plan)
    for n in names:shutil.copyfile(common/n,case/n)
    print("REGISTER",seed,sha(p.read_bytes()),flush=True)
for i in range(len(task.expect)):
    task.launch(i)
