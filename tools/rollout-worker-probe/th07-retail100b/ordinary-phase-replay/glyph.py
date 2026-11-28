"""Use the already frozen original-name glyph and signed native stocks, independent of replay."""
from pathlib import Path
import json,csv,hashlib,sys
import numpy as np
from PIL import Image,ImageDraw
from run import ROSTER,BASE,D,sha
sys.path.insert(0,str(Path('work/th14-rl').resolve()))
from scripts.audit_th07_normal_letty_reach import features,match,related
T=D/'th07-normal-letty-entry-audit/original-letty-camera-template.npz'
def run():
 results=[]
 with np.load(T,allow_pickle=False) as z:templates=z['name'],z['tail']
 for seed,(study,arm,role,terminal) in ROSTER.items():
    c=D/study/'raw'/f'{seed}-{arm}'
    tr=json.loads((c/'source-transfer.json').read_bytes())
    for n in ['native-input.csv','policy-trace.npz','record-stage1.bin','verified.json','official-policy.rpy']:assert sha(c/n)==tr['member_sha256'][n]
    with (c/'native-input.csv').open() as f:raw=list(csv.DictReader(f))
    by={int(r['tick']):r for r in raw}
    with np.load(c/'policy-trace.npz') as z:ticks=z['native_tick'];frames=z['frames']
    sc=match(features(frames),templates);hits=related(sc,ticks)
    i=int(hits[0]) if len(hits) else None;hit=None
    if i is not None:
        t=int(ticks[i]);hit=dict(tick=t,spares=int(by[t]['lives']),bombs=int(by[t]['bombs']),consecutive_scores=sc[i:i+3].tolist(),sha256=[hashlib.sha256(a.tobytes()).hexdigest() for a in frames[i:i+3]])
    life=[dict(tick=int(r['tick']),committed_misses=int(r['misses']),spares=int(r['lives']),bombs=int(r['bombs']),bombs_used=int(r['bombs_used'])) for prev,r in zip(raw,raw[1:]) if prev['misses']!=r['misses']]
    results.append(dict(seed=seed,source_role=role,original_camera_and_native_only=True,source_transfer_sha256=sha(c/'source-transfer.json'),template_sha256=sha(T),
                        earliest_glyph=hit,losses=life,terminal_tick=terminal,stocks_at_terminal=[int(by[terminal]['lives']),int(by[terminal]['bombs'])],game_over=True,stage2=False))
 (BASE/'ordinary-original-glyph-and-stocks.json').write_text(json.dumps(results,indent=2)+'\n')
 print([(r['seed'],r['earliest_glyph']) for r in results])
if __name__=='__main__':run()
