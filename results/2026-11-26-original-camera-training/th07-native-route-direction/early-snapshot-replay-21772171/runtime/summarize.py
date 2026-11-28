from pathlib import Path
import json,hashlib
import sys
base=Path(sys.argv[1]);r=json.loads((base/'equivalence-audit.json').read_bytes());src=base/'source'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def native_file(prefix):return [json.loads(l) for l in (src/prefix/'save.jsonl').read_bytes().splitlines()][0]
prefix=r['prefix'];ph=prefix.get('native',{});camera=prefix.get('cameras',{})
out=['# TH07 original opening reconstruction', '', 'One engineering source used a cold retail 1.00b Normal Reimu A Game Start on Accelerator. The frozen four-head visual parent controlled all 549 decisions from tick 4 to tick 2200. Its observed opening inventory was two spare lives, three Bombs and zero Power. The original VM was restored at tick 4 and received the exact recorded action words. Each measured continuation started at one of the resulting tick-2200 checkpoints.', '', f"**Original result.** {r['disposition']}. Opening ticks 4–2200 matched in {ph.get('matched')}/{ph.get('rows')} complete native rows. Both copies independently verified every applied input on {ph.get('applied_by_native_tick',[{}])[0].get('ticks')} native ticks. The comparison covers input, prior input, original event flags, stocks, player state, position and other recorded native fields. Each camera metric includes all physically observed decision packets.", '', '| Phase | Identical native ticks | Identical gray and HUD | Identical RGB | First contact on each copy |', '| --- | ---: | ---: | ---: | --- |']
def field(q,k):
    x=q.get(k,{})
    return f"{x.get('equal',0)}/{q.get('shared',0)}"
out.append(f"| Opening | {ph.get('matched',0)}/{ph.get('rows',0)} | {field(camera,'camera_sha256')} | {field(camera,'rgb_sha256')} | Recorded through the entire opening |")
for label,p in r['pairs'].items():
    n=p.get('native',{});c=p.get('render',{})
    hits=[str(arr[0]) if arr else 'none within 160' for arr in p.get('contact_ticks',[])]
    out.append(f"| {label} | {n.get('matched',0)}/{n.get('rows',0)} | {field(c,'camera_sha256')} | {field(c,'rgb_sha256')} | {' / '.join(hits)} |")
out.extend(['','The three fixed tapes and two closed-loop direction interventions each ran from both checkpoint copies. Their scope is engineering. The original movement source, stocks and references are private native gameplay, with no training rows exported from this experiment. A single source cannot establish equivalence for other original openings. Worst-case behavior at a near-contact state requires a separate prospective test.', '', '## Storage and timing',''])
for mark in ['origin','live','reconstruct']:
    if (src/mark/'save.jsonl').exists():
        snap=native_file(mark);out.append(f"- {mark} save took {snap['ms']/1000:.3f} s. The overlay occupied {snap['overlay_bytes']:,} bytes after saving.")
out.extend(['',f"Original evidence archive SHA-256 `{r['source_sha256']}`, {r['archive_bytes']:,} bytes. The camera movie compares live and reconstructed original playfields and amplifies per-pixel differences by six. The opening plays at 4× speed and each continuation at 1×.",''])
(base/'original-result.md').write_text('\n'.join(out),encoding='utf8')
