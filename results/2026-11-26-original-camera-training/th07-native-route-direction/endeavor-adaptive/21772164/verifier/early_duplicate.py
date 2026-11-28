"""Check the original natural and fixed-control duplicate before other restored suffixes are started."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

from outcome_check import inspect_outcome, require
from route_contract import load_contract
from stock_gate import validate

def digest(data):
    return hashlib.sha256(data).hexdigest()

def inspect(source):
    reg=source.json('registration.json')
    pivot=source.json('pivot.json')
    validate(pivot['phase_pair'],pivot)
    tick=pivot['tick']
    prefix, prefix_images=source.camera('prefix')
    require(prefix[-1]==pivot and [r['tick'] for r in prefix]==list(range(4,tick+1,4)), 'incomplete true prefix clocks')
    require(prefix_images[-1,13824:46080].tobytes()==source.read('anchor-rgb.bin') and prefix_images[-2,:10752].tobytes()==source.read('prior-gray.bin'), 'prefix camera provenance')
    originals=[]
    rng=[]
    for arm in ('s0-free','s0-fixed-tape'):
        require(source.present(arm+'/complete'),'unsealed physical branch '+arm)
        rows,cameras=source.camera(arm)
        require(all(rows[0][key]==pivot[key] for key in ('tick','word','spares','bombs','camera_sha256','rgb_sha256','phase_pair')),'restore anchor mismatch')
        raw=source.read(arm+'/raw.tgz')
        outcome=inspect_outcome(raw,rows,fixed_pair=True)
        end=outcome['endpoint_tick']
        with tarfile.open(fileobj=io.BytesIO(raw)) as z:
            names={m.name.removeprefix('./'):m for m in z.getmembers() if m.isfile()}
            read=lambda n:z.extractfile(names[n]).read()
            field=np.frombuffer(read('phase-native.bin'),'<i4').reshape(-1,25)
            words=np.frombuffer(read('practice-record-prefix.bin')[44:],'<u2').reshape(-1,2)
            require(read('restored-original-rgb.bin')==cameras[0,13824:46080].tobytes() and read('restored-original-gray.bin')==cameras[0,:10752].tobytes(),'native rephotograph')
        for q in prefix[:-1]:
            t=q['tick']
            require(np.all(words[t+1:t+5,0]==q['applied_mask']),'prefix requested input not consumed at '+str(t))
        times=np.arange(tick,end+1)
        require(np.array_equal(field[times,0],times) and np.array_equal(field[times,1],times),'native clock identity')
        require(np.array_equal(field[times,2],words[times,0]) and np.array_equal(field[times,3],words[times-1,0]) and np.array_equal(field[times,4],words[times,1]),'native word/slot identity')
        require(not np.any(words[tick+1:end+1,0]&2), 'new suffix Bomb')
        require(all(r['sampling_seed']==reg['streams'][0] for r in rows if 'applied_mask' in r),'source RNG stream')
        rng.append(source.read(arm+'/initial-rng.bin'))
        originals.append((outcome,field[times,:23],words,cameras))
    require(rng[0]==rng[1],'duplicate RNG differs')
    require(source.json('s0-fixed-tape/fixed-tape-source.json')==dict(source='s0-free',sha256=digest(source.read('s0-free/decisions.ndjson'))),'fixed tape not bound to live natural source')
    a,n,w,c=originals[0];b,m,k,d=originals[1]
    require(a==b and np.array_equal(n,m) and np.array_equal(w,k),'divergent native duplicate')
    return dict(passed=True,source_tick=tick,end_tick=a['endpoint_tick'],contact_tick=a['contact_tick'],
                natural_actions=a['applied_decisions'],native_states_exact=len(n),original_words_events_exact=len(w),gray_exact=int(np.all(c[:,:10752]==d[:,:10752],axis=1).sum()),rgb_exact=int(np.all(c[:,13824:46080]==d[:,13824:46080],axis=1).sum()),frames=len(c))

if __name__=='__main__':
    from native_reader import Source
    try: result=inspect(Source(Path(sys.argv[1])))
    except (ValueError,KeyError,OSError,IndexError,tarfile.TarError) as exc:
        print(json.dumps(dict(passed=False,reason=f'{type(exc).__name__}: {exc}')));sys.exit(1)
    print(json.dumps(result))
