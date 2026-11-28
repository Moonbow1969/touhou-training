from pathlib import Path
import os,json,time
here=Path.cwd()
pre=json.loads((here/'thread-proof.json').read_bytes())
q=pre['owned_qemu_host_pid']
tasks=Path('/proc')/str(q)/'task'
expected={r['host_tid']:r['effective_mask'] for r in pre['final_thread_bindings']}
for _ in range(140):
    if not tasks.is_dir():break
    timestamp=time.time_ns()
    masks={}
    for t in tasks.iterdir():
        try:masks[int(t.name)]=sorted(os.sched_getaffinity(int(t.name)))
        except ProcessLookupError:continue
    unknown=[(tid,mask) for tid,mask in masks.items() if mask!=expected.get(tid,[3])]
    active=here/'focus'/'physical-arms'
    print(json.dumps(dict(wall_ns=timestamp,checked_threads=len(masks),mask_mismatch=unknown,
                          arms_closed=len(active.read_text().splitlines()) if active.exists() else 0)),flush=True)
    if (here/'focus'/'final-qmp.jsonl').exists():break
    time.sleep(4)
