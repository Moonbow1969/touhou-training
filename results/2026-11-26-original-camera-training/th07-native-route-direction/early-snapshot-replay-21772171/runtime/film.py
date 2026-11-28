"""Render two original long-prefix copies and their physically exercised continuation pairs."""
from pathlib import Path
import json,subprocess,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
base=Path(sys.argv[1]);root=base/'source'
plan=json.loads((base/'registration.json').read_bytes())
audit=json.loads((base/'equivalence-audit.json').read_bytes())
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
out=base/'original-reconstruction-camera.mp4'
proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','824x360','-framerate','15','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
def tape(side):
    f=root/side/'cameras.bin'
    if not f.is_file():return None
    a=np.memmap(f,dtype=np.uint8,mode='r').reshape(-1,46272)
    return a[:,13824:46080].reshape(-1,3,112,96).transpose(0,2,3,1)
def show(a,b,i,tick,title,tempo):
    aa=a[i];bb=b[i]
    delta=np.abs(aa.astype('i2')-bb.astype('i2')).max(2)
    num=int((delta!=0).sum())
    diff=np.stack([np.minimum(delta*6,255),np.zeros_like(delta),np.zeros_like(delta)],axis=-1).astype('u1')
    img=Image.new('RGB',(824,360),(16,24,30));d=ImageDraw.Draw(img)
    d.text((12,6),f'TH07 retail 1.00b  |  real Normal Game Start 21772171  |  native tick {tick}',font=font,fill='white')
    for j,(x,label) in enumerate([(aa,'Original live path'),(bb,'Restored opening and recorded keys'),(diff,'Pixel difference amplified 6x')]):
        pos=12+270*j;d.text((pos,34),label,font=small,fill='#c5b994')
        img.paste(Image.fromarray(x).resize((222,259),Image.Resampling.NEAREST),(pos,59))
    d.text((12,326),f'{title}   /   {tempo}   /   changed camera pixels {num:,} of 10,752',font=font,fill='#d3dbdf')
    proc.stdin.write(img.tobytes())
try:
    a,b=tape('live'),tape('reconstruct')
    if a is not None and b is not None:
        for i in range(0,min(len(a),len(b)),4):show(a,b,i,4+i*4,'Applied opening tape', '4x playback')
    for test in list(plan['fixed_tapes'])+['learned-left','learned-right']:
        a,b=tape('A-'+test),tape('B-'+test)
        if a is None or b is None:continue
        for i in range(min(len(a),len(b))):show(a,b,i,2200+i*4,test,'1x playback')
finally:
    proc.stdin.close()
    if proc.wait():raise RuntimeError('ffmpeg')
print(out,out.stat().st_size)
