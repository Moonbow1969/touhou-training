"""Show the complete original camera actually observed by the frozen parent at four-tick decisions."""
from pathlib import Path
import sys,json,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
out=Path(sys.argv[1]);data=np.load(out/'original-rgb-m4-behavior.npz',allow_pickle=False);audit=json.loads((out/'whole-credit-audit.json').read_bytes())
rgb=data['rgb'].transpose(0,2,3,1);fields={k:data[k] for k in ('stage','tick','spares','bombs','power','sampled')}
movie=out/'ordinary-original-full-credit.mp4'
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','496x348','-framerate','15','-i','-','-an','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE)
directions=['up-left','up','up-right','left','neutral','right','down-left','down','down-right']
try:
    for i,raw in enumerate(rgb):
        im=Image.new('RGB',(496,348),(18,24,31));d=ImageDraw.Draw(im)
        im.paste(Image.fromarray(raw).resize((264,308),Image.Resampling.NEAREST),(6,28))
        d.text((6,4),'TH07 1.00b  |  Normal Reimu A  |  Ordinary Game Start',font=font,fill='white')
        tx=279;f=fields;move,fc,shoot,bomb=f['sampled'][i]
        for y,line in enumerate([f"Original seed 21772183",f"Stage {f['stage'][i]}    tick {f['tick'][i]}",f"Spare lives   {f['spares'][i]}",f"Bomb stock   {f['bombs'][i]}",f"Power   {f['power'][i]}",'',f'Movement   {directions[move]}',f'Focus   {fc}    Shoot   {shoot}',f'Bomb press   {bomb}','','Native clock playback','4 ticks / camera decision']):
            d.text((tx,38+y*22),line,font=small,fill='#e5eaec' if y<9 else '#a2bdc2')
        proc.stdin.write(im.tobytes())
    end=Image.new('RGB',(496,348),(18,24,31));e=ImageDraw.Draw(end);e.text((20,110),audit['outcome'],font=font,fill='white');e.text((20,148),f"Last original tick: {audit['last_native']['tick']}   Continue: {audit['last_native']['continues']}",font=font,fill='white')
    for _ in range(20):proc.stdin.write(end.tobytes())
finally:
    proc.stdin.close()
    if proc.wait():raise RuntimeError('film encoding')
print(movie,movie.stat().st_size)
