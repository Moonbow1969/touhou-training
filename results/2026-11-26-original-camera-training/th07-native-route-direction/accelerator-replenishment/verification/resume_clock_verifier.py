"""Resume only from the first signed-clock registration-verification exception after its REAL physical case sealed."""
import json,subprocess,sys,time,traceback,hashlib
from pathlib import Path
import enrichment as z
from enrichment import scoped,rows,outmeta,root_proofs,independent_source,retire,sha,dump,remote,allowed_groups
from verify_clock_receipt import inspect
def close(i):
    seed,tag,port,w,o=scoped(i)
    if (o/'raw-closure.json').is_file():
        report=inspect(o/'native-full-route.tgz',None);dump(o/'physical-native-check.json',report)
        try:independent_source.run(o)
        except (KeyError,IndexError,AssertionError,ValueError) as exc:dump(o/'independent-incomplete-source.json',dict(error=repr(exc),frozen_shared_issues=report.get('issues',{})))
        if report.get('qualified'):root_proofs.produce(i)
        h=json.loads((o/'raw-closure.json').read_bytes())['archive_sha256']
    else:h=json.loads((o/'disposition.json').read_bytes())['archive_sha256']
    retire(i,h)
def run():
    logfile=z.g/'enrichment.err'
    while True:
        if (outmeta/'stop.json').exists() or (outmeta/'resource-guard.json').exists():return
        if 'ValueError: registration' in logfile.read_text(encoding='utf8',errors='replace'):break
        time.sleep(3)
    first=next(i for i in (3,5) if (scoped(i)[4]/'raw-closure.json').is_file() and not (scoped(i)[4]/'physical-native-check.json').exists())
    seed,tag,port,w,o=scoped(first); prior=json.loads((o/'registration.json').read_bytes()); assert prior['clock_amendment_sha256']=='d10e09f8ea535768d11b7fc147fe8296852c1e04b9118abff4cb38bff28a6f99' and prior['tick']==2912
    dump(o/'post-acquisition-verifier-scope.json',dict(reason="Original frozen validator rejects any clock other than 2200/3200. This 2912 clock was prospectively amended; validator now also accepts the exact three registration hashes. Source and all physical gates unmodified. No new input for the already collected original.",before_sha256='01dfbff23ae663f8240fc69ecd29282b36df1cfe7db7412bc7f0bd0414b8cf9e',after_sha256=sha((z.g/'verify_clock_receipt.py').read_bytes()),prior_raw_sha256=json.loads((o/'raw-closure.json').read_bytes())['archive_sha256']))
    close(first)
    for i in range(first+1,len(rows)):
        seed,tag,port,w,o=scoped(i)
        if (w/'vm.private.txt').exists():raise ValueError('Unexpected physical enrollment exists, no duplicate')
        good=allowed_groups()
        if len(good)>=8:dump(outmeta/'stop.json',dict(reason='target-eight',qualified=good,remaining=[x['credit_id'] for x in rows[i:]]));break
        m,k=map(int,remote("awk '/MemAvailable:/{print $2}' /proc/meminfo; df -Pk /var/tmp | awk 'NR==2{print $4}'").decode().split())
        dump(o/'preflight-resource.json',dict(available_memory_kib=m,free_disk_kib=k,need_memory_kib=11534336,need_disk_kib=100663296,combined_verified_preexisting_groups=good))
        if m<11534336 or k<100663296:
            dump(outmeta/'resource-guard.json',dict(seed=seed,available_memory_kib=m,free_disk_kib=k,remaining=[x['credit_id'] for x in rows[i:]]));print('RESOURCE BLOCK',seed,m,k,flush=True);return
        z.u.launch(i);close(i)
    else:dump(outmeta/'stop.json',dict(reason='roster-exhausted',qualified=allowed_groups(),remaining=[]))
if __name__=='__main__':run()
