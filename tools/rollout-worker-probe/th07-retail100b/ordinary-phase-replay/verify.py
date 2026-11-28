"""Replay-only annotation against ordinary signed health, consumptions, losses and original handling."""
import argparse,csv,hashlib,io,json,struct,tarfile
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from phase_signature import phase_signature
D=Path('outputs/touhou-vision-261126');BASE=D/'th07-ordinary-letty-phase-replay'
ROSTER={21770821:('th07-contact-ppo-next-train','parent','train',8714),21770831:('th07-contact-ppo-confirmation','contact','held',8869)}
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(p):return json.loads(p.read_bytes())
ORDER=['nonspell1_sub38','normal_spell1_id3','nonspell2_sub39','normal_final_spell_id7']
def index(rows):
    d=defaultdict(list)
    for r in rows:d[int(r['tick'])].append(r)
    return d
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def pick(r,keys):return tuple(float(r[k]) for k in keys)
def stable(d,keywords):
    t={}
    for k,rs in d.items():
        vs={pick(r,keywords) for r in rs}
        if len(vs)==1:t[k]=vs.pop()
    return t
def compare(a,b):
    out={}
    for offset in (0,1):
        first=[t for t in a if 64<=t<=1024 and t-offset in b]
        whole=[t for t in a if t-offset in b]
        out[str(offset)]={'early':[sum(a[t]==b[t-offset] for t in first),len(first)],'full':[sum(a[t]==b[t-offset] for t in whole),len(whole)]}
    return out
def verify(seed,capture=None,original=None):
 s=capture or BASE/str(seed);study,arm,role,terminal=ROSTER[seed];reg=load(s/'registration.json');case=original or D/study/'raw'/f'{seed}-{arm}'
 proof=load(s/'source-custody.json');assert sha(s/'registration.json')==proof['registration_sha256'] and sha(s/'phase-source.tar.gz')==proof['sha256']
 for n,h in reg['original_sha256'].items():assert sha(case/n)==h
 with tarfile.open(s/'phase-source.tar.gz','r|gz') as z:raw={m.name:z.extractfile(m).read() for m in z if m.isfile()}
 assert {n:hashlib.sha256(b).hexdigest() for n,b in raw.items()}==proof['members'] and int(raw['replay/reader.exit'])==0
 game=rows(case/'native-input.csv');orig=index(game);loaded=list(csv.DictReader(io.StringIO(raw['replay/phase.csv'].decode())));rep=index(loaded)
 assert len(rep)==len(loaded)
 record=list(struct.iter_unpack('<HH',(case/'record-stage1.bin').read_bytes()[44:]))
 # Each live state capture is enclosed by repeated identical original memory reads; source input is independently decoded from its immutable stage record.
 keys={t:(int(rs[0]['word']),int(rs[0]['previous']),int(rs[0]['slot_event'])) for t,rs in rep.items()}
 bank={t:(record[t][0],record[t-1][0],record[t][1]) for t in range(1,len(record))}
 kcheck=compare(keys,bank);native_input=compare(stable(rep,('word','previous')),stable(orig,('word','previous_word')))
 a=stable(rep,('score','lives','bombs','misses','spent'));b=stable(orig,('score','lives','bombs','misses','bombs_used'))
 body=compare(a,b)
 posecmp=None;pose=None;reppose=None
 if reg['source_sidecar']:
  for n,h in reg['source_sidecar'].items():
   if n=='original-contact.csv' or (case/'contact-observer'/n).is_file():assert sha(case/'contact-observer'/n)==h
  pose=stable(index(rows(case/'contact-observer/original-contact.csv')),('x','y','state','respawn_countdown','lives','bombs','misses'))
  reppose=stable(rep,('player_x','player_y','state','countdown','lives','bombs','misses'))
  posecmp=compare(reppose,pose)
 def input_ok(t):return t in keys and t-1 in bank and keys[t]==bank[t-1]
 def state_ok(t):
  return t in a and t in b and a[t]==b[t] and input_ok(t) and (pose is None or (t in pose and pose[t]==reppose[t]))
 scans={t:phase_signature(rs[0]) for t,rs in rep.items()}
 def sig(t):
  if not state_ok(t) or not state_ok(t-1) or scans[t]!=scans[t-1]:return None
  return scans[t] if scans[t] in ORDER else None
 states={t:sig(t) for t in rep}
 mins={}
 for phase in ORDER:
  ts=[t for t,p in states.items() if p==phase]
  if ts:mins[phase]=ts[0]
 def observed(t):
  if t not in rep:return None
  r=rep[t][0];hp,maximum=int(r['hp']),int(r['max_hp']);boss=int(r['boss_present']) and maximum>0 and 0<=hp<=maximum
  return dict(tick=t,source_native_matched=state_ok(t),phase=states[t],phase_signature_one_tick=scans[t],spares=int(float(r['lives'])),bombs=int(float(r['bombs'])),misses=int(float(r['misses'])),boss_hp=hp if boss else None,boss_max_hp=maximum if boss else None,spell_timer_raw=int(r['spell_timer']),player_state=int(r['state']),replay_xy=[float(r['player_x']),float(r['player_y'])])
 losses=[]
 for r in game:
  t=int(r['tick'])
  if t>=len(record) or not record[t][1]&4 or (losses and losses[-1]['committed_miss_tick']==t):continue
  contacts=[i for i in range(max(1,t-24),t) if record[i][1]&2 and i in rep and i-1 in rep and int(rep[i-1][0]['state'])==0 and int(rep[i][0]['state'])==2]
  contact=contacts[-1] if contacts else None
  losses.append(dict(committed_miss_tick=t,contact_tick=contact,contact=observed(contact),committed_miss=observed(t),
   onset_zero_to_two_replay=(contact in rep and contact-1 in rep and int(rep[contact][0]['state'])==2 and int(rep[contact-1][0]['state'])==0) if contact else False))
 phases={}
 for tag in ORDER:
    ts=[t for t,p in states.items() if p==tag];phases[tag]=dict(direct_two_tick_witnesses=len(ts),first_observed=observed(ts[0]) if ts else None,last_observed=observed(ts[-1]) if ts else None)
 images=list(csv.DictReader(io.StringIO(raw['replay/gray.csv'].decode())));pixels=np.frombuffer(raw['replay/gray.bin'],np.uint8).reshape(-1,112,96)
 assert len(pixels)==len(images)
 with np.load(case/'policy-trace.npz',allow_pickle=False) as z:
  orig_t=z['native_tick'];orig_im=z['frames'];oi={int(t):i for i,t in enumerate(orig_t)}
  framepair=[]
  for r in images:
   t=int(r['tick'])
   if t not in oi:continue
   x=orig_im[oi[t]].astype('i2');y=pixels[int(r['seq'])].astype('i2')
   framepair.append(dict(tick=t,identical=bool(np.array_equal(x,y)),mean_absolute_error=float(np.abs(x-y).mean())))
  photo=dict(matched_policy_camera_ticks=len(framepair),exact_display_bytes=sum(r['identical'] for r in framepair),median_mae=float(np.median([r['mean_absolute_error'] for r in framepair])) if framepair else None,samples=framepair)
 native_end=max(rep);health_terminal=min(a.keys()&b.keys(),key=lambda v:abs(v-terminal))
 # Final contact, committed original miss and stock are the relevant physical endpoint gates; UI availability in playback can differ.
 fully=all(i['contact'] and i['contact']['source_native_matched'] and i['committed_miss'] and i['committed_miss']['source_native_matched'] and i['onset_zero_to_two_replay'] for i in losses)
 k=kcheck['1']['full'];src=native_input['1']['full'];state=body['0']['full'];pc=posecmp['0']['full'] if posecmp else None
 release=all((k[0]==k[1]>=8000,src[0]==src[1]>=7900,state[0]==state[1]>=7900,not pc or pc[0]==pc[1]>=7900,fully,len(losses)==3))
 endpoint=(native_end>=terminal-2 and t_in_source(health_terminal,terminal) and state_ok(health_terminal) and sum(r['committed_miss_tick']<=health_terminal for r in losses)==3)
 report=dict(seed=seed,source_role=role,diagnostic_role=reg['measurement_role'],optimizer_rows=0,registration_sha256=sha(s/'registration.json'),source_sha256=proof['sha256'],original_replay_sha256=reg['replay_sha256'],original_terminal_tick=terminal,last_replay_tick=native_end,last_independently_comparable_tick=health_terminal,terminal_or_last_playable_matched=bool(endpoint),replay_source_physics_qualified=bool(release),signed_original_outcome=load(case/'verified.json')['outcome'],whole_input_original_record_comparison=kcheck,whole_input_original_native_comparison=native_input,whole_original_stock_score_comparison=body,whole_original_pose_comparison=posecmp,run_limits='Playback reads original state directly. Original input is one slot earlier, while original stocks and score compare at the same native tick. Original held source lacks independent player-coordinate telemetry. Phase, HP and replay player coordinates come only from a twice-matched in-game memory bracket. Earliest tick is first independently matched adjacent pair; absence means no verified observation.',phase_witnesses=phases,losses=losses,images=photo,first_and_last=[min(rep),max(rep)],missing_ticks_in_span=max(rep)-min(rep)+1-len(rep),expected_positive_phase_order=ORDER,observed_phase_prefix=[phase for phase,t in sorted(mins.items(),key=lambda item:item[1])],boss_hp_source='1.00b Original PE HandleLifeCallback 0x41fdb9 reads life +0x2bb8 in comparison against threshold +0x2ebc. HUD block at 0x421e9b and 0x421ea4 divides life by maxLife (+0x2bbc). Records are double-read and must pass 0<=life<=maxLife, maxLife>0.')
 bad=[]
 for label,orig_map,replay_map in [('same_tick_score_and_stock',b,a),('same_tick_original_xy_state_and_stock',pose,reppose)]:
    if orig_map is None:continue
    for t in sorted(orig_map.keys()&replay_map.keys()):
        if orig_map[t]!=replay_map[t]:bad.append(dict(tick=t,field_group=label,ordinary=orig_map[t],replay=replay_map[t],prior_and_next_independently_agree=all(k in orig_map and k in replay_map and orig_map[k]==replay_map[k] for k in (t-1,t+1))))
 report['same_tick_disagreements']=bad
 report['scoped_phase_and_loss_event_proof']=dict(exact=bool(fully and len(losses)==3 and endpoint and bool(mins) and k[0]==k[1] and src[0]==src[1]),phase_event_ticks=mins,method='Exact native key, score, life/Bomb stock and (when available) XY/state at each claimed contact and each committed loss. Boss phase requires two consecutive independently matched samples; the event proof is distinct from the whole-source all-tick result.')
 (s/'phase-verification.json').write_text(json.dumps(report,indent=2)+'\n')
 print(seed,'qualified',release,endpoint,'input',k,src,'state',state,'pose',pc,'last',native_end,'phases',[(tag,mins[tag]) for tag in mins], 'losses',[(r['contact_tick'],r['committed_miss_tick'],r['contact']['phase'] if r['contact'] else None) for r in losses],flush=True)
 return report
def t_in_source(t,terminal):return terminal-2<=t<=terminal
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('--capture',type=Path);p.add_argument('--original',type=Path);a=p.parse_args();verify(a.seed,a.capture,a.original)
