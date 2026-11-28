from pathlib import Path
import json,sys,tarfile,io,csv,zipfile,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from run import D,BASE,ROSTER,sha
FILES=['registration.json','phase-source.tar.gz','source-custody.json','phase-verification.json','within-phase-progress.json']
def build():
 glyph={x['seed']:x for x in json.loads((BASE/'ordinary-original-glyph-and-stocks.json').read_bytes())}
 fig=plt.figure(figsize=(11.6,7.5),constrained_layout=True)
 gs=gridspec.GridSpec(2,5,figure=fig,width_ratios=[2.0,1.05,.83,.83,.83])
 summary=[];texts=[]
 for i,(seed,(study,arm,role,terminal)) in enumerate(ROSTER.items()):
  p=BASE/str(seed);rep=json.loads((p/'phase-verification.json').read_bytes());pr=json.loads((p/'within-phase-progress.json').read_bytes());c=D/study/'raw'/f'{seed}-{arm}';g=glyph[seed]
  with tarfile.open(p/'phase-source.tar.gz') as z:rows=list(csv.DictReader(io.TextIOWrapper(z.extractfile('replay/phase.csv'))))
  phases=rep['phase_witnesses'];first=phases['nonspell1_sub38']['first_observed'];spell=phases['normal_spell1_id3']['first_observed'];impact=rep['losses'][-1]['contact']
  ax=fig.add_subplot(gs[i,:2])
  select=[r for r in rows if int(r['tick'])>=first['tick'] and r['boss_present']=='1' and 0<=int(r['hp'])<=int(r['max_hp']) and int(r['max_hp'])>0]
  for label,color,flag in [('Nonspell 1','#307a99',False),('Lingering Cold','#be6237',True)]:
   ss=[r for r in select if (r['active']=='1' and r['spell_index']=='3')==flag]
   if ss:ax.scatter([int(r['tick']) for r in ss],[int(r['hp']) for r in ss],s=2,c=color,label=label,rasterized=True)
  if spell:ax.axvline(spell['tick'],color='#bb6439',linestyle=':',lw=1)
  if impact:ax.plot(impact['tick'],impact['boss_hp'],'x',color='black',ms=7)
  ax.set_title(f'{seed} · {role.upper()}',loc='left',fontweight='bold');ax.set_xlabel('Stage 1 native tick');ax.set_ylabel('Boss HP');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.legend(fontsize=8)
  with np.load(c/'policy-trace.npz',allow_pickle=False) as z:t=z['native_tick'];f=z['frames']
  for col,(label,event) in enumerate([('Letty name',g['earliest_glyph']['tick']),('First spell',spell['tick'] if spell else None),('Before last hit',impact['tick']-1 if impact else None)]):
   sub=fig.add_subplot(gs[i,col+2]);sub.set_axis_off()
   if event is not None:
    ix=int(np.searchsorted(t,event,side='right')-1);sub.imshow(f[ix],cmap='gray',vmin=0,vmax=255,interpolation='nearest');sub.set_title(f'{label}\noriginal t{t[ix]}',fontsize=9)
  row=dict(seed=seed,source_role=role,original_terminal_tick=terminal,first_glyph=g['earliest_glyph'],phase_gate=rep['scoped_phase_and_loss_event_proof'],all_tick_gate=rep['replay_source_physics_qualified'],pixel_exact=[rep['images']['exact_display_bytes'],rep['images']['matched_policy_camera_ticks']],observed_phases=rep['observed_phase_prefix'],final_contact=impact,phase_progress=pr.get('ID3'),original_replay_file_sha256=rep['original_replay_sha256'],evidence={n:sha(p/n) for n in FILES})
  summary.append(row)
  if 'ID3' in pr:
   a=pr['ID3'];texts.append(f"| {seed} ({role.upper()}) | {g['earliest_glyph']['tick']} ({g['earliest_glyph']['spares']}/{g['earliest_glyph']['bombs']}) | {first['tick']} ({first['spares']}/{first['bombs']}) | {spell['tick']} ({spell['spares']}/{spell['bombs']}) | {impact['tick']} | {a['hp_entry']} → {a['hp_contact']} ({100*a['fraction_of_observed_entry_hp_removed']:.1f}%) | {100*a['shot_native_fraction']:.1f}% |")
 fig.suptitle('Normal Reimu A · two original Letty encounters',fontsize=15,fontweight='bold')
 fig.savefig(BASE/'letty-phase-witnesses.png',dpi=170)
 (BASE/'results.json').write_text(json.dumps(dict(cases=summary,original_role_counts={'train':1,'held':1},additional_optimizer_rows=0,population='Two longest selected original credits of the specified policies; no population-level effect estimated.'),indent=2)+'\n')
 md=['# TH07 Normal Letty replay diagnosis','','Both official replays were selected from the longest ordinary Stage 1 credits. The same first contact-PPO controller played both original games with default resources and zero continues. Each registered replay was measured once. The held original contributes outcome evidence only.','',
 '| Original | First original name glyph (lives/Bomb) | Nonspell 1 (lives/Bomb) | Lingering Cold (lives/Bomb) | Fatal contact | Spell HP at entry → contact (% removed) | Shoot held during spell |','|---|---:|---:|---:|---:|---:|---:|',*texts,'',
 'Phase entries require adjacent native samples under the frozen phase signatures, verified original words and matching source stocks and score. The stage-specific encounter clock runs from the first confirmed phase sample to the final original contact. All HP values appear as twice-read original boss memory. The original code computes its HUD health fraction from fields +0x2bb8 and +0x2bbc. The fraction of spell HP removed uses the measured phase entry as its denominator.','',
 'Input consumption in replay mode matches the ordinary native record at tick minus one. Stock, cumulative Bomb use, score, and (where the source recorded it) player position and state are compared at the same tick. Each per-source report preserves every disagreement. Source 21770831 has no independent ordinary player position/state archive. Replay coordinates for that case are labeled accordingly. The three photographs for each case come from the ordinary controller’s sampled images, with the actual photograph tick shown.','',
 'Boss world coordinates and the bullet-damage immunity flag were unavailable. A long duration holding shoot, limited HP loss, and player movement can be measured independently. These observations do not establish the cause of lost damage.','', '![Original camera and HP witnesses](letty-phase-witnesses.png)','']
 (BASE/'README.md').write_text('\n'.join(md))
 archive=BASE/'th07-ordinary-letty-phase-two-originals.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for n in ['README.md','results.json','letty-phase-witnesses.png','ordinary-original-glyph-and-stocks.json']:z.write(BASE/n,n)
  for seed,(study,arm,role,terminal) in ROSTER.items():
   p=BASE/str(seed);c=D/study/'raw'/f'{seed}-{arm}'
   for n in FILES:z.write(p/n,f'{role}-{seed}/'+n,compress_type=zipfile.ZIP_STORED if n.endswith('gz') else zipfile.ZIP_DEFLATED)
   for n in ['record-stage1.bin','official-policy.rpy','source-transfer.json','verified.json','native-input.csv','policy-trace.npz','contact-observer/original-contact.csv','contact-observer/sidecar-transfer.json']:
    if (c/n).is_file():z.write(c/n,f'{role}-{seed}/ordinary/'+n)
  for n in ['phase-reader.c','snapshot_exact.h','passive_onset.c','physical.py','run.py','verify.py','glyph.py','progress.py','package.py']:
   z.write(Path(__file__).parent/n,'analysis/'+n)
 with zipfile.ZipFile(archive) as z:assert not z.testzip()
 (BASE/'archive.json').write_text(json.dumps(dict(file=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),records_sha256=sha(BASE/'results.json')),indent=2)+'\n')
 print(archive.name,sha(archive))
if __name__=='__main__':build()
