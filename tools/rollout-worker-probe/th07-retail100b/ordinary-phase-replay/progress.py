"""Measure resource and within-spell HP histories in each source using a verified physical phase."""
from pathlib import Path
import sys,io,csv,tarfile,json,struct,hashlib
import numpy as np
from run import BASE,D,ROSTER,sha
def run(seed):
 study,arm,role,end=ROSTER[seed];p=BASE/str(seed);original=D/study/'raw'/f'{seed}-{arm}'
 v=json.loads((p/'phase-verification.json').read_bytes()); assert v['source_role']==role
 with tarfile.open(p/'phase-source.tar.gz') as z: ph={int(r['tick']):r for r in csv.DictReader(io.TextIOWrapper(z.extractfile('replay/phase.csv')))}
 with (original/'native-input.csv').open() as f: ordinary={int(r['tick']):r for r in csv.DictReader(f)}
 record=list(struct.iter_unpack('<HH',(original/'record-stage1.bin').read_bytes()[44:]))
 changed={int(r['tick']) for r in v['same_tick_disagreements']};first=v['phase_witnesses']['normal_spell1_id3']['first_observed'];last=v['losses'][-1]['contact']
 out=dict(seed=seed,source_role=role,reference_physics_all_ticks=v['replay_source_physics_qualified'],event_gate=v['scoped_phase_and_loss_event_proof']['exact'],
  native_boss_xy=None,native_boss_invulnerability=None,reason='Boss world coordinates and invulnerability were not recorded. Firing occupancy and health changes alone do not identify line-of-fire alignment, hittability or the fraction of projectiles that land.',input_word_sha256=sha(original/'record-stage1.bin'),source_sha256=v['source_sha256'],ordinary_file_sha256=sha(original/'native-input.csv'))
 if not first or not last or not v['scoped_phase_and_loss_event_proof']['exact'] or last['phase']!='normal_spell1_id3':
  out['outcome']='No exact nonempty first-spell-to-contact interval.'
 else:
  a,b=int(first['tick']),int(last['tick']);times=range(a,b+1)
  samples=[t for t in times if t in ph and t not in changed and ph[t]['active']=='1' and ph[t]['spell_index']=='3' and ph[t]['supervisor']=='2' and int(ph[t]['max_hp'])>0 and 0<=int(ph[t]['hp'])<=int(ph[t]['max_hp'])]
  assert a in samples and b in samples
  xy=np.array([[float(ph[t]['player_x']),float(ph[t]['player_y'])] for t in samples]); hp0=int(ph[a]['hp']);hp1=int(ph[b]['hp']);lower=[t for t in samples if int(ph[t]['hp'])<hp0]
  bombs=[]
  for t in sorted(ordinary):
   if t-1 not in ordinary or ordinary[t-1]['bombs_used']==ordinary[t]['bombs_used']:continue
   bombs.append(dict(tick=t,spares=int(ordinary[t]['lives']),bombs_after=int(ordinary[t]['bombs']),cumulative_used=int(ordinary[t]['bombs_used'])))
  shot=sum(bool(record[t][0]&1) for t in range(a,b))
  spans={}; exposure=[t for t in samples if t<b];hp_drop_ticks=[];hp_raise_ticks=[]
  for t in exposure:
   if t+1 not in ph or t+1 in changed:continue
   delta=int(ph[t]['hp'])-int(ph[t+1]['hp'])
   if delta>0:hp_drop_ticks.append(t+1)
   if delta<0:hp_raise_ticks.append(t+1)
  for key in ['nonspell1_sub38','normal_spell1_id3']:
   e=v['phase_witnesses'][key]['first_observed']
   if not e:continue
   t=e['tick'];spans[key]=dict(tick=t,starting_spares=e['spares'],starting_bombs=e['bombs'],cumulative_native_bomb_activations=int(ordinary[t]['bombs_used']),player_xy=e['replay_xy'],boss_hp=e['boss_hp'])
  out.update(phase_entries=spans,final_contact=v['losses'][-1],terminal=ordinary[end],original_bomb_activations=bombs,ID3=dict(first_two_tick_witness=a,contact_tick=b,elapsed_native_ticks=b-a,half_open_action_interval=[a,b],
   actual_original_wall_seconds=(int(ordinary[b]['ns'])-int(ordinary[a]['ns']))/1e9,measured_replay_wall_seconds=(int(ph[b]['pre_ns'])-int(ph[a]['pre_ns']))/1e9,
   shoot_held_native_ticks=shot,shot_native_fraction=shot/(b-a),source_phase_samples=len(samples),phase_sample_extent_inclusive=b-a+1,
   hp_entry=hp0,hp_contact=hp1,hp_at_committed_last_miss=v['losses'][-1]['committed_miss']['boss_hp'],raw_hp_bar_max=int(ph[a]['max_hp']),first_exact_tick_below_entry_hp=lower[0] if lower else None,
   entry_to_first_measured_hp_decrement_ticks=lower[0]-a if lower else None,net_hp_drop=hp0-hp1,fraction_of_observed_entry_hp_removed=(hp0-hp1)/hp0,hp_drop_transition_observations=len(hp_drop_ticks),hp_increase_transition_observations=len(hp_raise_ticks),
   player_replay_xy_at_entry=xy[0].tolist(),player_replay_xy_at_contact=xy[-1].tolist(),player_replay_xy_min=xy.min(axis=0).tolist(),player_replay_xy_max=xy.max(axis=0).tolist(),player_replay_xy_p10_p50_p90=np.quantile(xy,[.1,.5,.9],axis=0).tolist(),
   pose_reference_type=('ordinary and replay, same tick' if v['whole_original_pose_comparison'] is not None else 'native replay only; ordinary archive has no independent player XY'),
   raw_spell_timer_entry=int(ph[a]['spell_timer']),raw_spell_timer_contact=int(ph[b]['spell_timer'])))
 (p/'within-phase-progress.json').write_text(json.dumps(out,indent=2)+'\n')
 print(seed,out.get('ID3',out.get('outcome')))
 return out
if __name__=='__main__':run(int(sys.argv[1]))
