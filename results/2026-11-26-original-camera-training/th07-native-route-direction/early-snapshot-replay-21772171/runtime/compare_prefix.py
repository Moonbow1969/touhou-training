"""Compare independent original native per-tick witnesses and original replay slots."""
import argparse, hashlib, io, json, struct, tarfile
from pathlib import Path

NATIVE=struct.Struct('<25i')
SLOT=struct.Struct('<HH')

def digest(data):return hashlib.sha256(data).hexdigest()

def compare(a,b,lo,hi):
    if lo<1 or lo>hi:raise ValueError('native clock interval')
    ns=[a[0],b[0]]; rs=[a[1],b[1]]
    if any(len(x)<(hi+1)*NATIVE.size for x in ns) or any(len(x)<44+(hi+1)*4 for x in rs):raise ValueError('short original witness')
    failures=[];matched=0;stable=0
    for t in range(lo,hi+1):
        rows=[NATIVE.unpack_from(x,t*NATIVE.size) for x in ns]
        slots=[SLOT.unpack_from(x,44+4*t) for x in rs]
        prev=[SLOT.unpack_from(x,44+4*(t-1))[0] for x in rs]
        valid=all((r[0],r[1],r[23],r[24])==(t,t,1,0) and (r[2],r[4])==slot and r[3]==p for r,slot,p in zip(rows,slots,prev))
        stable+=int(valid)
        if valid and rows[0][:23]==rows[1][:23] and slots[0]==slots[1]:matched+=1
        else:failures.append(dict(tick=t,stable=valid,changed_native_fields=[i for i in range(23) if rows[0][i]!=rows[1][i]],slots=slots))
    return dict(start=lo,end=hi,rows=hi-lo+1,stable=stable,matched=matched,qualified=not failures,failures=failures,hashes=[[digest(n),digest(r)] for n,r in zip(ns,rs)])

def source(path,t):
    with tarfile.open(path) as ar:
        files={Path(x.name).name:x for x in ar.getmembers() if x.isfile()}
        return tuple(ar.extractfile(files[k]).read() for k in (f'anchor-native-{t}.bin',f'anchor-record-{t}.bin'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('a',type=Path);p.add_argument('b',type=Path);p.add_argument('out',type=Path);p.add_argument('--end',type=int,default=2200)
    args=p.parse_args();report=compare(source(args.a,args.end),source(args.b,args.end),4,args.end)
    # Each independent archive must also prove that the requested four-tick tape
    # reached the original. Matching two identically stale archives is insufficient.
    from audit_end import applied,rows
    report['applied_by_native_tick']=[]
    for path in (args.a,args.b):
        logged=rows(path.parent/'decisions.ndjson')
        clock=[r['tick'] for r in logged if 'applied_mask' in r]
        check=applied(logged,source(path,args.end)[1])
        check['all_registered_clocks']=clock==list(range(4,args.end,4))
        report['applied_by_native_tick'].append(check)
    report['qualified']=report['qualified'] and all(q['qualified'] and q['all_registered_clocks'] for q in report['applied_by_native_tick'])
    args.out.write_text(json.dumps(report,indent=2)+'\n');raise SystemExit(0 if report['qualified'] else 1)
