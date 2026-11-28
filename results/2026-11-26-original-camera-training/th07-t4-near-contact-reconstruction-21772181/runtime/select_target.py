import numpy as np,json,struct,tarfile,sys,hashlib
from pathlib import Path
w=Path(__file__).resolve().parent;repo=w.parents[3];d=repo/'outputs/touhou-vision-261126';s=d/'th07-ordinary-t4-full-credit-pilot-21772181';o=d/'th07-t4-near-contact-reconstruction-21772181'
plan=json.loads((o/'registration.json').read_bytes());assert hashlib.sha256((s/'actual-ordinary-evidence.tgz').read_bytes()).hexdigest()==plan['source_archive_sha256']
with tarfile.open(s/'source/credit/raw.tgz') as z:
    p=np.frombuffer(z.extractfile('./phase-native.bin').read(),'<i4').reshape(-1,25);r=np.frombuffer(z.extractfile('./practice-record-prefix.bin').read()[44:],'<u2').reshape(-1,2)
valid=[]
for val in np.flatnonzero(r[:,1]&2):
    t=int(val);a=(t-32)//4*4
    if a<28:continue
    supported=all(p[x,0]==p[x,1]==x and p[x,23]==1 and p[x,24]==0 and p[x,2]==r[x,0] and p[x,4]==r[x,1] for x in [t-1,t,a-1,a])
    if supported and (p[t-1,9],p[t,9])==(0,2) and all(p[x,11]==p[x,12]==0 for x in (t-1,t,a-1,a)) and p[a-1,9]==p[a,9]==0:
        valid.append((t,a))
assert valid[0]==(plan['target']['contact_tick'],plan['target']['target_tick'])
(o/'factual-contact-selection.json').write_text(json.dumps({'eligible_original_pairs':valid,'chosen':valid[0],'previous_and_onset_native_rows':[p[valid[0][0]-1].tolist(),p[valid[0][0]].tolist()],'target_tminus1_and_t':[p[valid[0][1]-1].tolist(),p[valid[0][1]].tolist()]},indent=2)+'\n')
