"""Recover original RGB/HUD, human-readable physical labels and behavior from the signed packet tape."""
import io,tarfile,sys,json,hashlib
from pathlib import Path
import numpy as np
out=Path(sys.argv[1]);c=out/'source/credit'
rows=[json.loads(s) for s in (c/'decisions.ndjson').read_bytes().splitlines()];rows=[r for r in rows if 'sampled'in r]
a=np.memmap(c/'cameras.bin',dtype='u1',mode='r').reshape(-1,46280)[:len(rows)]
index={s:np.asarray([r[s] for r in rows]) for s in ('stage','tick','flags','word','spares','bombs','sampled','logp','value','applied_mask','ns')}
index['rgb']=a[:,13824:46080].reshape(-1,3,112,96);index['gray']=a[:,:10752].reshape(-1,112,96);index['hud']=a[:,10752:13824].reshape(-1,3,16,64)
for s in ('power','misses','state','bomb_active','border','slot_event','x_bits','y_bits'):
    data=np.asarray([r['phase_pair'][1][s] for r in rows],dtype='<i4')
    if s in ('x_bits','y_bits'):data=data.view('<f4')
    index[s.split('_bits')[0]]=data
index['native_pair_known']=np.asarray([r['phase_pair'][0]['tick']==r['tick']-1 and r['phase_pair'][1]['tick']==r['tick'] for r in rows])
np.savez_compressed(out/'original-rgb-m4-behavior.npz',**index)
meta={'role':'new technical TRAIN-source feasibility, frozen root policy only','schema':{k:{'shape':v.shape,'dtype':str(v.dtype)} for k,v in index.items()},'note':'Physical event times live in original stage word/event records. Native x,y,stock,phase and RGB were logged separately from legacy grayscale actor inputs. ns is guest monotonic, stage-specific tick is the original engine clock. Verify partial final window from native TSV/audit before any later use.','original_raw_sha256':json.loads((out/'whole-credit-audit.json').read_bytes())['source_sha256'],'npz_sha256':hashlib.sha256((out/'original-rgb-m4-behavior.npz').read_bytes()).hexdigest()}
(out/'rgb-behavior-schema.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta['npz_sha256'],len(rows),index['rgb'].shape)
