"""Advance exactly the unplayed supplement clock slots after a signed prospective root prerequisite."""
from pathlib import Path
import hashlib,io,json,tarfile,sys,shlex
from physical import r,remote,sha,dump
w=Path(__file__).resolve().parent;d=r/"outputs/touhou-vision-261126/th07-native-route-direction/accelerator"
a=Path(sys.argv[1]);h=sys.argv[2];assert sha(a.read_bytes())==h
m=json.loads(a.read_bytes());assert '2912' in a.read_text() and all(str(x) in a.read_text() for x in (21772133,21772137,21772141))
for seed in (21772133,21772137,21772141):
    c=w/str(seed);o=d/str(seed);old=o/"registration.json"
    reg=json.loads(old.read_bytes()); assert reg['tick']==3200 and reg['anchor_ticks']==[3200]
    if seed==21772133:
        vm=(c/"vm.private.txt").read_text().strip()
        audit=remote("cd "+vm+'/focus; test ! -e original-start-utc && test ! -d prefix && test -f original-run-before-clock-amendment.sh && echo no-gameplay').decode().strip()
        assert audit=='no-gameplay'
    else:assert not (c/"vm.private.txt").exists()
    oldsha=sha(old.read_bytes());(o/"registration-pre-clock-amendment.json").write_bytes(old.read_bytes())
    reg.update(tick=2912,anchor_ticks=[2912],clock_amendment_sha256=h,prior_registration_sha256=oldsha)
    p=old.with_suffix('.tmp');dump(p,reg);p.replace(old)
    newsha=sha(old.read_bytes())
    note=dict(seed=seed,old_tick=3200,effective_tick=2912,original_registration_sha256=oldsha,actual_registration_sha256=newsha,central_clock_amendment_sha256=h,disposition_before_change="No physical original Game Start or policy decisions. 133 only had its private guest boot; exact launcher confirmed gated before any game input." if seed==21772133 else "No private source guest created.")
    if seed==21772133:
        shell=(c/'run.sh').read_bytes();assert oldsha.encode() in shell
        (c/'effective-clock-run.sh').write_bytes(shell.replace(oldsha.encode(),newsha.encode()))
        # Preserve both implementation provenance and the shell gate that prevented dispatch.
        (o/'execution-binding-pre-clock-amendment.json').write_bytes((o/'execution-binding.json').read_bytes())
        initial=json.loads((o/'execution-binding.json').read_bytes())
        gate=remote('cd '+vm+'/focus; cat run.sh')
        (c/'clock-prelaunch-gate.sh').write_bytes(gate)
        initial['names']['run.sh']=sha(gate);initial['names']['effective-clock-run.sh']=sha((c/'effective-clock-run.sh').read_bytes());initial.update(registration_sha256=newsha,pre_registration_sha256=oldsha,clock_amendment_sha256=h)
        dump(o/'execution-binding.json',initial)
        note['pre_game_assertion']='no original-start-utc and no prefix directory in private VM supervisor, after gate installed'
        buf=io.BytesIO()
        with tarfile.open(fileobj=buf,mode='w:gz') as tar:
            for n in ['registration.json','execution-binding.json','registration-pre-clock-amendment.json','execution-binding-pre-clock-amendment.json']:tar.add(o/n,arcname=n)
            tar.add(c/'effective-clock-run.sh',arcname='effective-clock-run.sh')
            tar.add(a,arcname='central-clock-amendment.json')
        remote("set -eu; cd "+vm+'/focus; test ! -d prefix; test ! -e original-start-utc; tar xzf -; bash -n effective-clock-run.sh; sha256sum registration.json effective-clock-run.sh >clock-amendment.release.prepared',buf.getvalue())
    dump(o/'clock-amendment.json',note);print(seed,newsha,flush=True)
# Only release the initially blocked pregame after all three prospective changes are sealed.
vm=(w/'21772133/vm.private.txt').read_text().strip()
remote("cd "+vm+'/focus && test ! -e original-start-utc && test ! -e clock-amendment.release && mv clock-amendment.release.prepared clock-amendment.release')
