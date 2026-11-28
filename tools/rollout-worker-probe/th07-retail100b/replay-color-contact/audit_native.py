"""Audit the exact saved camera gate and all observed readouts before any filtering."""
from pathlib import Path
from collections import Counter
import argparse, csv, hashlib, io, json, struct, tarfile

def audit(study, original):
    registration=json.loads((study/'registration.json').read_bytes())
    proofs=json.loads((study/'verified.json').read_bytes())
    digest=json.loads((study/'source-custody.json').read_bytes())['source_sha256']
    with (study/'source.tar.gz').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    with tarfile.open(study/'source.tar.gz','r|gz') as source:
        tables={m.name:list(csv.DictReader(io.StringIO(source.extractfile(m).read().decode()))) for m in source
                if m.name in {'replay/camera-gates.csv','replay/native-state.csv'}}
    record=(original/'record-stage1.bin').read_bytes()
    assert hashlib.sha256(record).hexdigest()==registration['stage1_record_sha256']
    word=list(struct.iter_unpack('<HH',record[44:]))
    def keys_at(r,shift,events):
        t=int(r['tick'])-shift
        if t<1 or t>=len(word):return None
        return int(r['word'])==word[t][0] and int(r['previous'])==word[t-1][0] and (not events or int(r['slot_event'])==word[t][1])
    def counts(rows,shift,events):
        out=Counter(keys_at(r,shift,events) for r in rows)
        return dict(agree=out[True],disagree=out[False],outside=out[None])
    gates=[r for r in tables['replay/camera-gates.csv'] if int(r['post_same'])]
    poses=[r for r in proofs['windows']]
    details=[]
    per_tick={int(r['tick']):r for r in gates}
    for window in poses:
        t=window['center']; negative=window['kind']=='control'
        event_hits=[i for i in range(t-24,t+25) if word[i][1]&2]
        details.append(dict(center=t,kind=window['kind'],exact_saved_gate_words=counts([per_tick[i] for i in range(t-24,t+25) if i in per_tick],1,False),
            ordinary_contact_flag_ticks=event_hits,control_has_no_contact=not event_hits if negative else None,
            native_state_at_center=window['at']['state'] if window['at'] else None))
    direct=tables['replay/native-state.csv']
    out=dict(seed=registration['seed'],registration_sha256=hashlib.sha256((study/'registration.json').read_bytes()).hexdigest(),
             source_sha256=digest,stable_saved_gate=counts(gates,1,False),
             all_replay_rows_against_record=counts(direct,1,True),
             wrong_clock_all_replay_rows=counts(direct,0,True),
             windows=details)
    (study/'unfiltered-input-audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['seed'],out['stable_saved_gate'],out['all_replay_rows_against_record'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('original',type=Path);a=p.parse_args();audit(a.study,a.original)
