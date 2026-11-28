from pathlib import Path
import hashlib, io, json, shlex, time
import numpy as np
from PIL import Image
from guest_admin import work, repo, run, host, case
import subprocess

out=repo/'outputs/touhou-vision-261126/th07-native-route-direction/equivalence-21772171'
reference=repo/'outputs/touhou-vision-261126/th07-nonspell1-phase-witness-21770501/raw/21770501/configured-practice.png'
templates=np.load(repo/'work/th07-route-engineering/driver/scenario-glyphs.npz',allow_pickle=False)
v='/var/tmp/th07-original-branch/native-v6'
def inside(cmd):
    return run('set -eu\nchroot '+v+'/wine /usr/bin/env HOME=/root DISPLAY=:73 WINEARCH=win32 WINEPREFIX=/tmp/th14-probe-wine /bin/sh -ec '+shlex.quote(cmd))
def photo(name):
    buf=inside('scrot -o /capture/'+name+'.png; cat /capture/'+name+'.png')
    (out/(name+'.png')).write_bytes(buf)
    return np.asarray(Image.open(io.BytesIO(buf)).convert('RGB'))
def keys(*seq):
    assert all(key in ('z','Down','Up','Left','Right') for key in seq)
    inside(' '.join(f'xdotool keydown {key}; sleep .12; xdotool keyup {key}; sleep .53;' for key in seq))
def iou(im,template,x,y):
    h,w=template.shape
    source=im[y:y+h,x:x+w].min(2)>210
    return float((source&template).sum()/max(1,(source|template).sum()))

if __name__=="__main__":
    att=run("""set -eu
v=/var/tmp/th07-original-branch/native-v6
for i in $(seq 1 125); do test ! -s "$v/capture/target-only.tsv" || break; sleep 1; done
test -s "$v/capture/target-only.tsv" && test ! -e "$v/capture/allow-practice-attach"
p=$(pgrep -x th07.exe); test "$(readlink /proc/$p/root)" = "$v/wine"
if grep -i thprac /proc/$p/maps; then exit 9; fi
chroot "$v/wine" /usr/bin/env DISPLAY=:73 sh -ec 'w=$(cat /capture/window); xdotool windowraise "$w"; xdotool windowfocus "$w"; xdotool getwindowgeometry "$w"'
cat "$v/capture/initial-hashes.txt" "$v/capture/target-only.tsv"
""").decode()
    (out/"original-identity.txt").write_text(att)
    fixture=repo/"work/th07-retail-census/resources-ordinary/no-policy/21751201-parent"
    def original_ref(name,im):
        ref=np.asarray(Image.open(fixture/(name+".png")).convert("L").resize((100,75)),dtype=float)
        a=np.asarray(Image.fromarray(im).convert("L").resize((100,75)),dtype=float)
        a-=a.mean();ref-=ref.mean()
        return float((a*ref).sum()/max(1e-9,np.linalg.norm(a)*np.linalg.norm(ref)))
    baseline=repo/"outputs/touhou-vision-261126/th07-focus-counterfactual-21772061/title-0.png"
    ref=np.asarray(Image.open(baseline).convert("RGB"))
    roi=ref[204:226,414:474].min(2)>210
    source_score=0
    for i in range(33):
        snap=photo("title-ready")
        source_score=max(iou(snap,roi,x,204) for x in range(408,421))
        if source_score>.78:break
        if i==10:
            inside("xdotool keydown Escape; sleep .1; xdotool keyup Escape")
        time.sleep(.30)
    else:raise ValueError(("exact selected ordinary Start title not witnessed",source_score))
    scores={"ordinary_start_glyph":source_score}
    for step in ("difficulty","character","shot"):
        keys("z")
        for k in range(20):
            screen=photo(step+"-qualified")
            scores[step]=original_ref(step,screen)
            if scores[step]>.78:break
            time.sleep(.15)
        else:raise ValueError((step,scores))
    (out/"engineering-menu.json").write_text(json.dumps(dict(route="ordinary Game Start, no thprac module or practice attach, original rank/shot validated again natively",menu_source_sha256={k:hashlib.sha256((out/(k+"-qualified.png")).read_bytes()).hexdigest() for k in ("difficulty","character","shot")},prior_genuine_scene_correlation=scores),indent=2))
    print("ORDINARY ORIGINAL shot selector",scores,flush=True)
