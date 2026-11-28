from pathlib import Path
import sys,hashlib,io,tarfile,json
import numpy as np
w=Path(__file__).resolve().parent;repo=w.parents[3];data=repo/'outputs/touhou-vision-261126'
o=data/'th07-t4-near-contact-reconstruction-21772181';s=data/'th07-ordinary-t4-full-credit-pilot-21772181';case=o/'source';src=s/'source/credit'
sys.path.insert(0,str(w.parent/'replay-equivalence-21772171'))
from compare_prefix import compare,SLOT
from audit_end import rows,render,applied
sys.path.insert(0,str(w.parent/'ordinary-no-bomb-series'));from series import remote
v=(w.parent/'ordinary-anchor-21772181/vm.private.txt').read_text().strip()
def pair(file):
    with tarfile.open(file) as z:return tuple(z.extractfile(n).read() for n in ('./phase-native.bin','./practice-record-prefix.bin'))
f=rows(src/'decisions.ndjson');r=rows(case/'decisions.ndjson')
last=r[-1]['tick'];t=2496;limit=2560
a,b=pair(src/'raw.tgz'),pair(case/'native-actual.tgz')
result=dict(physical_last=last,endpoint=r[-1]['endpoint'],source_sha=hashlib.sha256((o/'near-contact-original-evidence.tgz').read_bytes()).hexdigest(),full_native=compare(a,b,4,last),opening=compare(a,b,4,min(t,last)),suffix=compare(a,b,t,last) if last>=t else None,applied=applied(r,b[1]),render_all=render([q for q in f if q['tick']<=last],r))
result['contact_ticks']=[[x for x in range(t,last+1) if SLOT.unpack_from(y[1],44+4*x)[1]&2] for y in (a,b)]
result['miss_ticks']=[[x for x in range(t,last+1) if SLOT.unpack_from(y[1],44+4*x)[1]&4] for y in (a,b)]
result['qualified_physical']=last==limit and result['full_native']['qualified'] and result['applied']['qualified']
cmd='cd '+v+'/focus/near-first-21772181 && cat >outputs.py && export PYTHONPATH=$HOME/.local/share/toho-ml/distributed-ppo/venv/lib/python3.14/site-packages:/usr/lib/python3/dist-packages OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; taskset -c 26 $HOME/.local/share/toho-ml/distributed-ppo/venv/bin/python outputs.py'
model=json.loads(remote(cmd,(w/'model_outputs.py').read_bytes()));(o/'root-camera-output-pairs.json').write_text(json.dumps(model,indent=2)+'\n')
result['requested_history']=[dict(tick=q['tick'],actor_input_exact=q['factual_input_float_sha256']==q['reconstructed_input_float_sha256'],rgb_exact=q['exact_rgb'],max_move_probability_distance=q['movement_total_variation'],move_argmax=q['move_argmax'],common_rng_sample_exact=q['actual_sample']==q['restored_common_rng_sample']) for q in model['requested_history']]
(o/'reconstruction-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(last,result['qualified_physical'],result['contact_ticks'],result['requested_history'])
