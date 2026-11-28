"""Replay root's actual offline float verifier on each individual original's qualified collector interpreter."""
import sys,json,time,tarfile,io
from pathlib import Path
import physical
from physical import scoped,expect,r,remote,sha,dump
sys.path.insert(0,str(r/"work/th07-history-witness"))
from verify_route_root_logits import prepare
verifier=r/"work/th07-history-witness/reforward_route_on_host.py"
def produce(i):
    seed,tag,port,w,o=scoped(i)
    st=w/"root-actor-evidence";st.mkdir(exist_ok=True);line=prepare(o,st)
    vm=(w/"vm.private.txt").read_text().strip();buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as f:
        f.add(verifier,arcname='model_check.py')
        for n in line["source_sha256"]:f.add(st/n,arcname=n)
    command=('cd '+vm+'/focus && umask 077 && mktemp -d root-check.XXXXXXXX > root-check-location && cd "$(cat root-check-location)" && tar xzf - && '
      'export PYTHONPATH=$HOME/.local/share/toho-ml/distributed-ppo/venv/lib/python3.14/site-packages:/usr/lib/python3/dist-packages OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; '
      'taskset -c 26 "$HOME/.local/share/toho-ml/distributed-ppo/venv/bin/python" model_check.py ../parent.ts .')
    z=json.loads(remote(command,buf.getvalue()));assert z["four_draws_by_stream"]==line["original_recorded_draws"]
    z.update(line,role="Offline same-collector root re-forward from exact original image and RNG",host="accelerator",runtime_checker_sha256=sha(verifier.read_bytes()))
    dump(o/"root-policy-reforward-v2.tmp",z);(o/"root-policy-reforward-v2.tmp").replace(o/"root-policy-reforward-v2.json")
    print(seed,"same collector TRUE",flush=True)
if __name__=='__main__':
    pending=set(range(4))
    while pending:
        for i in list(pending):
            seed,tag,port,w,o=scoped(i)
            if (o/"disposition.json").exists() or (o/"root-policy-reforward-v2.json").exists():pending.discard(i);continue
            if (o/"case-directions.json").exists():
                if json.loads((o/"case-directions.json").read_bytes())["all_physical_controls_qualified"]:produce(i)
                pending.discard(i)
        if pending:time.sleep(3)
