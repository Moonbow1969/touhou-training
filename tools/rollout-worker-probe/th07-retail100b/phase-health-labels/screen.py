"""Prospective screen of exactly the originals admitted to the four-host root update."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('work/th14-rl').resolve()))
from scripts.audit_th07_normal_letty_reach import features,match,related
D=Path('outputs/touhou-vision-261126');OUT=D/'th07-root-parent-letty-hp-train';F=D/'th07-contact-timed-ppo-root-four-host/report.json'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def run():
 result=read(F); a6=result['parent_sha256']; assert a6.startswith('a6e1dec') and len(result['sources'])==21
 template=D/'th07-normal-letty-entry-audit/original-letty-camera-template.npz'
 with np.load(template) as t: pair=t['name'],t['tail']
 rows=[]
 for enrolled in result['sources']:
  seed=enrolled['seed']
  options=[d for d in result['rosters'] if (D/d/'raw'/f'{seed}-parent/official-policy.rpy').exists()]
  assert len(options)==1;study=options[0];raw=D/study/'raw'/f'{seed}-parent'
  assert sha(raw/'source-transfer.json')==enrolled['source_sha256'] and sha(raw/'record-stage1.bin')==enrolled['raw_stage_sha256'];tr=read(raw/'source-transfer.json')
  assert tr['protocol_sha256']==result['rosters'][study] and sha(D/study/'protocol.json')==tr['protocol_sha256']
  lane,=[r for r in read(D/study/'protocol.json')['lanes'] if r['seed']==seed]
  assert lane['role']=='train' and lane['sha256']==a6 and lane['native_rank']==1
  trace=raw/'policy-trace.npz';assert sha(trace)==tr['member_sha256'][trace.name]
  with np.load(trace,allow_pickle=False) as z:
   ticks=z['native_tick']; frames=z['frames'];scores=match(features(frames),pair);hits=related(scores,ticks)
   glyph=None
   if len(hits):
    i=int(hits[0]);glyph=dict(tick=int(ticks[i]),scores=scores[i:i+3].tolist(),frame_sha256=[hashlib.sha256(im.tobytes()).hexdigest() for im in frames[i:i+3]])
  rows.append(dict(seed=seed,study=study,origin_host=lane['host'],role=lane['role'],terminal_tick=enrolled['stage1_end_tick'],source_transfer_sha256=enrolled['source_sha256'],actor=a6,replay_sha256=sha(raw/'official-policy.rpy'),original_letty_glyph=glyph))
 # Distinct original hosts first, then physically deepest signed original credits. Up to eight total.
 candidates=sorted((r for r in rows if r['original_letty_glyph']),key=lambda r:(-r['terminal_tick'],r['seed']))
 chosen=[];seen=set()
 for r in candidates:
  if r['origin_host'] not in seen:chosen.append(r);seen.add(r['origin_host'])
 for r in candidates:
  if len(chosen)>=8:break
  if r not in chosen:chosen.append(r)
 j=dict(role='Prospective original TRAIN source screen for passive boss HP labeling only',source_report_sha256=sha(F),glyph_template_sha256=sha(template),originals=rows,eligible_with_frozen_glyph=len(candidates),selection='One deepest demonstrated original per represented host, then remaining demonstrated originals by descending terminal tick, tie by seed. Maximum eight; no simulation or held entries.',selected=[r['seed'] for r in chosen])
 out=OUT/'prospective-source-screen.json'
 with out.open('x') as f:json.dump(j,f,indent=2)
 print('qualified',len(candidates),'selected',[(r['seed'],r['origin_host'],r['terminal_tick'],r['original_letty_glyph']['tick']) for r in chosen])
if __name__=='__main__':run()
