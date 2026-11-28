"""Independently qualify the observed adaptive pilot, actual exposures and frozen twin; empty branches remain unknown."""
import argparse, hashlib, json, tarfile
from pathlib import Path
import csv,io
import numpy as np
from verify_route import Source
from stock_gate import validate
def sha(file):
 with file.open('rb') as stream:
  return hashlib.file_digest(stream,'sha256').hexdigest()

def evaluate(file, R):
 assert sha(R)=='3c22dd4e68bd300dd2ea54c3d0e21a3676b223d10e0f7651d47dc0d64f4ca9b4'
 seed=21772154
 s=Source(file);pre,img=s.camera('prefix');reg=s.json('registration.json');assert reg['registered_protocol_sha256']==sha(R)
 first=pre[0];last=pre[-1];issued=[r for r in pre if 'applied_mask' in r];gaps=[(a['tick'],b['tick']) for a,b in zip(pre,pre[1:]) if b['tick']!=a['tick']+4]
 result=dict(seed=seed,role='engineering',scientific_rows=0,registry_sha256=sha(R),source_sha256=sha(file),native_game_start_tick=first['tick'],native_initial_stock=[first['spares'],first['bombs']],last_prefix_tick=last['tick'],prefix_actions=len(issued),prefix_observed_clock_gaps=gaps,first_actor_ns=first['ns'],last_prefix_actor_ns=last['ns'],prefix_native_ticks_sec=(last['tick']-first['tick'])*1e9/(last['ns']-first['ns']),anchor=None,physical_branch_count=0,known_branches={},live_save_ms=None,live_restore_ms=[])
 if not s.present('pivot.json'):
  result.update(status='technical before registered stable anchor',exact_hardware_gate=False)
  return result
 p=s.json('pivot.json');t=p['tick'];assert p==last and p['rgb_sha256']==hashlib.sha256(s.read('anchor-rgb.bin')).hexdigest()
 validate(p['phase_pair'],p)
 assert s.read('prior-gray.bin')==img[-2,:10752].tobytes() and pre[-2]['tick']==t-4
 cs=[json.loads(row) for row in s.read('anchor-candidates.ndjson').splitlines()];assert cs[-1]['eligible'] and cs[-1]['tick']==t and not any(c['eligible'] for c in cs[:-1])
 result['anchor']=dict(tick=t,stock=[p['spares'],p['bombs']],word=p['word'],candidate_count=len(cs),failed_candidates=[dict(tick=c['tick'],reason=c['reason']) for c in cs if not c['eligible']],rgb_sha256=p['rgb_sha256'])
 result['live_save_ms']=json.loads(s.read('saved.jsonl').splitlines()[0])['ms']
 rf=s.json('policy-reforward.json') if s.present('policy-reforward.json') else {}
 raw_twin={};physical=[];pg=None
 for arm in reg['branch_order']:
  if not s.present(arm+'/raw.tgz'):continue
  result['physical_branch_count']+=1
  restore=json.loads(s.read(arm+'/restore.jsonl').splitlines()[0]); result['live_restore_ms'].append(restore['ms'])
  rows,px=s.camera(arm);end=rows[-1]['tick'];act=[r for r in rows if 'applied_mask' in r]
  with tarfile.open(fileobj=io.BytesIO(s.read(arm+'/raw.tgz'))) as z:
   files={m.name.removeprefix('./'):m for m in z.getmembers() if m.isfile()}
   def exact(n):return z.extractfile(files[n]).read()
   binding=json.loads(exact('post-mount-pid-binding.json'));assert binding['menu_marker_absent_after_mount']
   sample=json.loads(exact('first-four-words-binding.ndjson').splitlines()[0]);assert sample['two_reads_identical'] and sample['previous_packet_tick']==4 and sample['observed_packet_tick']==8
   proof=[json.loads(l) for l in exact('prefix-gap-proof.ndjson').splitlines()] if 'prefix-gap-proof.ndjson' in files else []
   assert [(r['previous_packet_tick'],r['observed_packet_tick']) for r in proof]==gaps
   if 'practice-record-prefix.bin' not in files or 'phase-native.bin' not in files:
    result['known_branches'][arm]=dict(source_sealed=False,actual_end_tick=end,terminal=None,native_admission=False);continue
   rec=np.frombuffer(exact('practice-record-prefix.bin')[44:],'<u2').reshape(-1,2)
   native=np.frombuffer(exact('phase-native.bin'),'<i4').reshape(-1,25)
   assert all(np.array_equal(rec[a:b+1],x['source_record_words_events']) for (a,b),x in zip(gaps,proof))
   pref=[]
   for r,v in zip(pre,pre[1:]):
    exp=rec[r['tick']+1:v['tick']+1,0];assert len(exp)==v['tick']-r['tick']
    if not np.all(exp==r['applied_mask']):pref.append(dict(tick=r['tick'],requested=r['applied_mask'],actual=exp.tolist()))
   candidate_prefix=dict(complete_original_records_through_pivot=True,gaps_accepted_only_for_engineering=gaps,slots_with_changed_consumption=pref,strict_4tick_prefix=not (gaps or pref),gap_proofs=proof)
   if pg is None:pg=candidate_prefix
   else:assert pg==candidate_prefix
   anchors=[exact('restored-original-gray.bin')==px[0,:10752].tobytes(),exact('restored-original-rgb.bin')==px[0,13824:46080].tobytes(),rows[0]['rgb_sha256']==p['rgb_sha256'],rows[0]['phase_pair']==p['phase_pair'],rows[0]['word']==p['word']]
   idx=np.arange(t,end+1);known=(native[idx,23]==1)&(native[idx,24]==0)
   true_words=np.all(native[idx[known],2]==rec[idx[known],0]) and np.all(native[idx[known],3]==rec[idx[known]-1,0]) and np.all(native[idx[known],4]==rec[idx[known],1])
   maskpass=sum(bool(np.all(rec[r['tick']+1:min(end,r['tick']+4)+1,0]==r['applied_mask'])) for r in act)
   forced=[(int(bool(r['applied_mask']&32))-int(bool(r['applied_mask']&16))+1)*3+int(bool(r['applied_mask']&128))-int(bool(r['applied_mask']&64))+1 for r in act if r['tick']<t+16]
   hits=idx[1:][(rec[idx[1:],1]&2)!=0];hit=int(hits[0]) if len(hits) else None
   endpoint=(rows[-1]['kind']==4 and hit is not None and end-hit<=4) or (end==t+160 and hit is None and rows[-1].get('endpoint')=='horizon')
   valid=(s.present(arm+'/complete') and all(anchors) and known.all() and true_words and maskpass==len(act) and [r['tick'] for r in act]==list(range(t,end,4)) and not np.any(rec[t+1:end+1,0]&2) and (arm not in reg['directions'] or all(x==reg['directions'][arm] for x in forced)) and endpoint and rf.get(arm,{}).get('issued_native_words_reproduced')==len(act)==rf.get(arm,{}).get('sampled_four_heads_reproduced'))
   row=dict(terminal='contact' if hit else ('right_censored_H160' if endpoint else None),first_contact=hit,contact_offset=None if hit is None else hit-t,last_camera=end,actions=len(act),native_requests_proven=maskpass,state_known=int(known.sum()),state_row_count=len(idx),missing_state_ticks=idx[~known].tolist(),words_match_on_known=bool(true_words),forced_or_observed_directions=forced,actuation_and_model_and_native_exact=bool(valid));result['known_branches'][arm]=row;physical.append(bool(valid))
   if arm in ('natural','fixed-natural-tape'):raw_twin[arm]=(native[idx],rec[idx],px)
 result['prefix_receipt']=pg;dup=False
 if len(raw_twin)==2:
  n,x,cam=raw_twin['natural'];m,y,pix=raw_twin['fixed-natural-tape'];k=min(len(n),len(m));both=(n[:k,23]==1)&(m[:k,23]==1)&(n[:k,24]==0)&(m[:k,24]==0);equal=np.all(n[:k,:23]==m[:k,:23],axis=1);rgb=min(len(cam),len(pix))
  dup=bool(len(n)==len(m) and np.all(both&equal) and np.array_equal(x,y))
  result['duplicate']=dict(native_fully_exact=dup,common_ticks=k,states_both_observed=int(both.sum()),identical_states_equal=int((both&equal).sum()),tape_keys_events_equal=np.array_equal(x,y),compare_frames=rgb,gray_exact=int(np.all(cam[:rgb,:10752]==pix[:rgb,:10752],axis=1).sum()),rgb_exact=int(np.all(cam[:rgb,13824:46080]==pix[:rgb,13824:46080],axis=1).sum()))
 result['live_restore_median_ms']=float(np.median(result['live_restore_ms'])) if result['live_restore_ms'] else None
 result['strict_five_suffixes_with_native_duplicate']=bool(len(physical)==5 and all(physical) and dup)
 result['exact_hardware_gate']=bool(result['strict_five_suffixes_with_native_duplicate'])
 result['strict_entire_prefix_and_suffix']=bool(pg is not None and pg['strict_4tick_prefix'] and result['exact_hardware_gate'])
 return result
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('archive',type=Path)
 parser.add_argument('registration',type=Path)
 args=parser.parse_args()
 print(json.dumps(evaluate(args.archive,args.registration),indent=2))
