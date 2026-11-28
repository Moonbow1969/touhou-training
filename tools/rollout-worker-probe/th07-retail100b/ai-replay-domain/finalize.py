"""Atomically publish training inputs only after every frozen original replay has a verified disposition."""
from verify import *
import time,traceback
def main():
    plan=read(S/'protocol.json');seeds=[r['seed'] for r in plan['sources']];rows={};errors={}
    while len(rows)<len(seeds):
        for seed in seeds:
            case=S/str(seed)
            if seed in rows or not(case/'source-custody.json').exists():continue
            try:
                row=verify(seed)
                rows[seed]=row;errors.pop(str(seed),None)
                print('VERIFIED',seed,row['camera_rows'],row['paired_training_rows'],row['source_audit_sha256'],flush=True)
            except Exception as e:
                msg=traceback.format_exc()
                if errors.get(str(seed))!=msg: print('ERROR',seed,msg,flush=True)
                errors[str(seed)]=msg
        save(S/'capture-progress.json',dict(registered=7,sealed=len(rows),roles='train',rows=[rows[k] for k in seeds if k in rows],verification_errors=errors))
        if len(rows)<len(seeds):time.sleep(5)
    valid=[rows[k] for k in seeds if rows[k]['paired_training_rows']>0]
    save(S/'qualified-train.json',dict(role='train',protocol_sha256=sha(S/'protocol.json'),human_protocol_sha256=plan['human_protocol_sha256'],
        preflight_amendment_sha256=sha(S/'preflight-effective.json'),registered=len(seeds),sealed=len(rows),admitted=len(valid),rows=valid,
        omitted_sources=[k for k in seeds if not rows[k]['paired_training_rows']],camera_rows=sum(r['camera_rows'] for r in rows.values()),
        paired_training_rows=sum(r['paired_training_rows'] for r in valid)))
    print('FINAL',sha(S/'qualified-train.json'),flush=True)
if __name__=='__main__':main()
