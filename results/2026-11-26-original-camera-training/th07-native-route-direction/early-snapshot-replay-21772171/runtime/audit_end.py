"""Audit both physical render timelines and each requested key on its own original slots."""
import io,json,sys,tarfile
from pathlib import Path
from compare_prefix import compare,SLOT
def rows(source):return [json.loads(row) for row in source.read_bytes().splitlines()]
def end_witness(arm):
    with tarfile.open(arm/'raw.tgz') as archive:
        files={Path(n.name).name:n for n in archive.getmembers() if n.isfile()}
        return tuple(archive.extractfile(files[n]).read() for n in ('phase-native.bin','practice-record-prefix.bin'))
def applied(source,record):
    failures=[];count=0
    for row in source:
        if 'applied_mask' not in row:continue
        for tick in range(row['tick']+1,row['tick']+5):
            if 44+4*(tick+1)>len(record) or SLOT.unpack_from(record,44+4*tick)[0]!=row['applied_mask']:failures.append(tick)
            count+=1
    return dict(ticks=count,mismatches=failures,qualified=not failures)
def render(a,b):
    aa={r['tick']:r for r in a if 'camera_sha256' in r}
    bb={r['tick']:r for r in b if 'camera_sha256' in r}
    shared=sorted(aa.keys()&bb.keys())
    out={'shared':len(shared),'left':len(aa),'right':len(bb)}
    for key in ['camera_sha256','rgb_sha256']:
        changed=[t for t in shared if aa[t][key]!=bb[t][key]]
        out[key]=dict(equal=len(shared)-len(changed),mismatch_ticks=changed)
    return out
def audit(case):
    output={'role':'engineering','training_examples':0,'disposition':(case/'disposition').read_text().strip(),'pairs':{},'prefix':{}}
    sources=[case/k for k in ('live','reconstruct')]
    if all((s/'decisions.ndjson').is_file() for s in sources):
        logs=[rows(s/'decisions.ndjson') for s in sources]
        output['prefix']['cameras']=render(*logs)
        output['prefix']['endpoints']=[{k:r[-1].get(k) for k in ('tick','endpoint','spares','bombs','rejection')} for r in logs if r]
    if (case/'prefix-comparison.json').exists():
        output['prefix']['native']=json.loads((case/'prefix-comparison.json').read_bytes())
        from compare_prefix import source
        output['prefix']['applied']=[applied(l,source(d/'prefix-witness.tgz',2200)[1]) for d,l in zip(sources,logs)]
    for a in sorted(case.glob('A-*')):
        if not a.is_dir():continue
        b=case/('B-'+a.name[2:])
        if not (b/'raw.tgz').is_file():continue
        try:
            witnesses=[end_witness(s) for s in (a,b)]
            la,lb=[rows(s/'decisions.ndjson') for s in (a,b)]
            end=min(la[-1]['tick'],lb[-1]['tick'])
            w=compare(*witnesses,2200,end)
            key=[applied(l,r[1]) for l,r in zip((la,lb),witnesses)]
            hits=[[t for t in range(2201,end+1) if SLOT.unpack_from(s[1],44+4*t)[1]&2] for s in witnesses]
            ok=(end==2360 and all(l[-1].get('endpoint')=='horizon' for l in [la,lb]) and w['qualified'] and all(q['qualified'] for q in key))
            output['pairs'][a.name[2:]]=dict(full_native_match=ok,native=w,applied=key,render=render(la,lb),contact_ticks=hits)
        except (KeyError,OSError,ValueError) as err:output['pairs'][a.name[2:]]=dict(full_native_match=False,reason=str(err))
    pre=output['prefix']
    output['whole_physical_test_passed']=(pre.get('native',{}).get('qualified') and all(q['qualified'] for q in pre.get('applied',[])) and len(output['pairs'])==5 and all(q['full_native_match'] for q in output['pairs'].values())) or False
    return output
if __name__=='__main__':
    case=Path(sys.argv[1]);(case/'equivalence-audit.json').write_text(json.dumps(audit(case),indent=2)+'\n')
