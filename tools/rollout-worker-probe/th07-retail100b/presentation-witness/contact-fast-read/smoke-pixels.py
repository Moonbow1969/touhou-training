from pathlib import Path
import hashlib,json,subprocess,numpy as np
from PIL import Image
p=Path('work/th07-pivot-throughput/ordinary-contact-fast-read')
d=Path('outputs/touhou-vision-261126/th07-ordinary-contact-ack-pilot')
rows=[]
for seed in (21770631,21770632):
    root=d/'raw'/f'{seed}-parent'
    source=root/'full-opening.png'
    # Root screenshot is 800x600; the physically attested original window occupied x=0,y=0,640x480.
    im=Image.open(source).convert('RGB');assert im.width>=640 and im.height>=480
    raw=np.asarray(im.crop((0,0,640,480)))
    bgrx=np.zeros((480,640,4),dtype='uint8');bgrx[:,:,:3]=raw[:,:,::-1]
    out=subprocess.check_output(['wsl','--',f'./{p.as_posix()}/smoke-pixels'],input=bgrx.tobytes())
    z=raw[16:464,32:416].astype('int32');y=(19595*z[:,:,0]+38470*z[:,:,1]+7471*z[:,:,2]+32768)>>16
    expected=(((y.reshape(112,4,96,4).sum(axis=3)+2)//4).sum(axis=1)+2)//4
    hud=(raw[96:128,496:624].astype('int32').reshape(16,2,64,2,3).sum(axis=(1,3))+2)//4
    check=expected.astype('uint8').tobytes()+hud.transpose(2,0,1).astype('uint8').tobytes()
    assert out==check and len(out)==13824
    rows.append(dict(seed=seed,source_opening_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),member_expected=json.loads((root/'source-transfer.json').read_bytes())['member_sha256']['full-opening.png'],two_c_reducers_and_independent_python_bytes_exact=len(out),payload_sha256=hashlib.sha256(out).hexdigest()))
    assert rows[-1]['source_opening_sha256']==rows[-1]['member_expected']
(p/'pixel-smoke.json').write_text(json.dumps(dict(passed=True,rows=rows,producer_sha256=hashlib.sha256((p/'render_fence').read_bytes()).hexdigest()),indent=2)+'\n')
