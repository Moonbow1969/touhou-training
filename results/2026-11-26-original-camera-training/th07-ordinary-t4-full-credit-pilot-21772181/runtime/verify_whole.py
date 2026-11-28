"""Independently verify physical four-tick action windows, stock, full color and mode."""
from pathlib import Path
import csv,io,json,struct,tarfile,hashlib
import numpy as np
def audit(case):
    trace=case/'credit'
    endpoint=(trace/'endpoint.json')
    end=json.loads(endpoint.read_bytes()) if endpoint.exists() else {}
    rows=[json.loads(x) for x in (trace/'decisions.ndjson').read_bytes().splitlines()] if (trace/'decisions.ndjson').exists() else []
    act=[r for r in rows if 'applied_mask' in r]
    result=dict(outcome=end.get('endpoint','technical-unknown'),endpoint=end,decisions=len(act),eligible=False,stage2_first_observation=next((r for r in rows if r.get('stage')==2),None),max_stage=max((r.get('stage',1) for r in rows),default=None))
    if not act or not (trace/'raw.tgz').exists():return result
    orig=np.memmap(trace/'cameras.bin',dtype='u1',mode='r').reshape(-1,46280); obs=[r for r in rows if 'rgb_sha256'in r]
    def digest(a):return hashlib.sha256(a).hexdigest()
    assert len(orig)==len(obs)
    result['gray_hud_rgb_metadata_verified']=all(digest(p[:13824])==r['camera_sha256'] and digest(p[13824:46080])==r['rgb_sha256'] and tuple(p[46272:46280].view('<u4'))==(r['stage'],r['flags']) for p,r in zip(orig,obs))
    with tarfile.open(trace/'raw.tgz') as f:
        files={Path(k.name).name:k for k in f.getmembers() if k.isfile()}
        def raw(k):return f.extractfile(files[k]).read()
        native=list(csv.DictReader(io.StringIO(raw('native-input.csv').decode())))
        applied=list(csv.DictReader(io.StringIO(raw('applied.csv').decode())))
        stock=int(native[-1]['stage'])
        stages={int(k[12:-4]):np.frombuffer(raw(k)[44:],'<u2').reshape(-1,2) for k in files if k.startswith('record-stage') and k.endswith('.bin')}
        if 'practice-record-prefix.bin' in files:stages[stock]=np.frombuffer(raw('practice-record-prefix.bin')[44:],'<u2').reshape(-1,2)
        result['archive_sealed']='archive.sealed'in files
        result['physical_button_receipt_count']=len(applied)
        result['zero_continues']=all(int(r['continues'])==0 for r in native)
        result['rank_shot']=sorted(set((r['rank'],r['shot']) for r in native))
        result['last_native']={k:native[-1][k] for k in ('stage','tick','retry','continues','lives','bombs','misses','bombs_used','flags','score')}
        result['counter_reset_at_stage_entry']=[{k:r[k] for k in ('stage','tick','lives','bombs','misses','bombs_used')} for i,r in enumerate(native) if i==0 or native[i-1]['stage']!=r['stage']]
        good=0;covered=0;partial=0;bad=[];gaps=[];facts={}
        for s in sorted(stages):
            tape=stages[s]
            phname=f'phase-native-stage{s}.bin' if s!=stock else 'phase-native.bin'
            ph=np.frombuffer(raw(phname),'<i4').reshape(-1,25) if phname in files else np.zeros((0,25),dtype='<i4')
            upto=min(len(ph),len(tape));ii=np.arange(upto); idx=(ii>0)&(ph[:upto,23]==1)&(ph[:upto,24]==0)
            ids=ii[idx];consistent=np.all(ph[ids,:2]==ids[:,None],axis=1)&(ph[ids,2]==tape[ids,0])&(ph[ids,3]==tape[ids-1,0])&(ph[ids,4]==tape[ids,1])
            events=np.flatnonzero(tape[:,1]&2);misses=np.flatnonzero(tape[:,1]&4)
            facts[s]=dict(original_slots=len(tape),known_consistent_phase_ticks=int(consistent.sum()),known_phase_tick_rows=int(len(ids)),unknown_phase_ticks=list(sorted(set(range(1,len(tape)))-set(ids.tolist()))),raw_contact_ticks=events.tolist(),native_miss_event_ticks=misses.tolist())
        for i,r in enumerate(act):
            s,t,mask=r['stage'],r['tick'],r['applied_mask'];tp=stages.get(s)
            if i+1<len(act) and act[i+1]['stage']==s and act[i+1]['tick']!=t+4:gaps.append([s,t,act[i+1]['tick']])
            if tp is None or t+1>=len(tp):bad.append((i,s,t,'no successor slot'));continue
            n=min(4,len(tp)-1-t);a=applied[i] if i<len(applied) else {}
            if a.get('camera_tick')!=str(t) or a.get('requested_word')!=str(mask) or not np.all(tp[t+1:t+1+n,0]==mask):bad.append((i,s,t,'applied slot mismatch'));continue
            covered+=n; good+=1; partial+=int(n<4)
        result.update(per_stage=facts,verified_applied_decisions=good,verified_consumed_original_ticks=covered,partial_terminal_or_transition_windows=partial,unverified_decisions=bad,cadence_gaps=gaps,technical_controller_issues=json.loads((trace/'cadence-issues.json').read_bytes()) if (trace/'cadence-issues.json').exists() else ['unsealed'])
        term=(result['outcome']=='native-game-over' and native[-1]['retry']=='1' and float(native[-1]['lives'])==0 and float(native[-1]['misses'])>=3) or (result['outcome']=='native-ending' and 'native-ending-state.txt' in files)
        result['native_terminal_proved']=bool(term)
        result['eligible']=bool(term and result['gray_hud_rgb_metadata_verified'] and result['archive_sealed'] and good==len(act)==len(applied) and result['zero_continues'] and result['rank_shot']==[('1','0')] and not gaps and not result['technical_controller_issues'])
    return result
