"""Render the original-level study table directly from the signed six-credit join."""
from pathlib import Path
from verify_retry_source import load
def make(d):
    q=load(d/'six-originals.json');a=q['metrics']['all_contexts'];h=q['metrics']['precontact'];rows=q['per_source']
    table=[]
    for r in sorted(rows,key=lambda x:(x['host'],x['seed'])):
        t=r['precontact_tv'];st=r['spares_bombs_end']
        pct=f"{100*t['mean_tv']:.2f}%" if t['mean_tv'] is not None else 'unavailable'
        table.append(f"| {r['host'].title()} | {r['seed']} | {r['ack']}/{r['opportunities']} | {r['terminal']:,} | {st[0]} / {st[1]} | {r['bombs_spent']} | {t['n']} | {pct} |")
    label=h['source_bootstrap_95'];gap=h['missing_known_opportunities']
    text=f"""# Two passive cameras before original TH07 collisions

Six complete Normal Reimu A TRAIN Game Starts used the same frozen six-title policy on the legacy grayscale camera. The original learned actor opened, verified and hashed the passive one-tick-old framebuffer packet before the model call. A separate native reader recorded actual player contact and independently matched the original replay event bit and subsequent Bomb or miss. The physical reward, observations used for actions and action sampler stayed on the original legacy path.

**Stage 2 arrival was {q['physical_stage2']}/{q['physical_credits']}.** Across {q['contacts']} directly witnessed contacts, {h['exact_windows']} exact paired camera histories lay 8 through 32 native ticks before contact; {gap} additional scheduled histories lacked paired evidence. Mean joint variation of the four action distributions was **{100*h['mean_by_window']:.2f}%** in the confirmed pre-contact windows. All original decision times with complete paired histories had a mean of {100*a['mean_by_window']:.2f}% across {a['exact_windows']:,} contexts. The mean weighting each original equally was {100*h['mean_of_original_means']:.2f}% for pre-contact observations. The host-stratified whole-original bootstrap interval was {100*label[0]:.2f}% to {100*label[1]:.2f}%, based on only six games.

| Host | Seed | External ACK / decisions | Stage 1 terminal tick | Final spares / Bombs | Bombs spent | Exact pre-contact windows | Mean pre-contact TV |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

![Per-original action-distribution effects and terminal outcomes](six-originals.png)

The temporal input required actual accepted images for the current and preceding four-tick decisions on each camera. Direct contact required the original player-state transition from 0 to 2 and the same-tick replay event 0x2. Missing intervals retain unknown status. Each marker compares the same frozen network on two inputs at the identical original decision; all game outcomes were observed under legacy-camera controls. A change in a probability distribution alone does not establish better survival.

[All six original-level numerical results and grouped uncertainty](six-originals.json) · [Four-source registration](protocol.json) · [Raw new ordinary source archives with SHA-256](released-originals.json) · [First two originals and their authenticated evidence](../th07-ordinary-contact-fast-read-pilot/) · [Earlier two-host qualification](../th07-ordinary-contact-ack-pilot/)
"""
    (d/'README.md').write_text(text,encoding='utf-8',newline='\n')
if __name__=='__main__':
    import sys
    make(Path(sys.argv[1]))
