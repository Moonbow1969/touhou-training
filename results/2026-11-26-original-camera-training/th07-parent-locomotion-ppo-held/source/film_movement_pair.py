"""Show both actual qualified same-seed original cameras against their measured wall time."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def font(size):
    for path in (Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')):
        if path.exists():return ImageFont.truetype(str(path),size)
    return ImageFont.load_default()

def run(parent, movement, out, baseline_title, challenger_title):
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    clips=[]
    for p in (parent, movement):
        with np.load(p/'policy-trace.npz')as z:
            ts=z['camera_ns'];times=(ts-ts[0])/1e9
            native = np.genfromtxt(p/'native-input.csv', delimiter=',', names=True, dtype=None, encoding='ascii')
            original = np.searchsorted(native['ns'], ts, side='right') - 1
            if (original < 0).any() or not np.array_equal(native['tick'][original], z['native_tick']):
                raise ValueError('Movie camera and native stage clock do not match')
            c=dict(frames=z['frames'],action=z['action'],ticks=z['native_tick'],times=times,
                   stages=native['stage'][original],
                   controls=np.genfromtxt(p/'controls.csv',delimiter=',',names=True,dtype=None))
        for name in ('full-opening','native-continue','settled-scorecard'):
            c[name]=Image.open(p/(name+'.png')).convert('RGB').crop((0,0,640,480)).resize((448,336),Image.Resampling.LANCZOS)
        clips.append(c)
    fps=15
    total=max(s['times'][-1]+.07 for s in clips)+5
    writer=subprocess.Popen([ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                  '-s','896x392','-r',str(fps),'-i','pipe:0','-c:v','libx264','-threads','1','-crf','22',
                  '-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    small=font(12);title=font(18);body=font(15)
    for k in range(int(np.ceil(total*fps))):
        t=k/fps
        canvas=Image.new('RGB',(896,392),'#101820')
        draw=ImageDraw.Draw(canvas)
        for n,s in enumerate(clips):
            x=448*n
            draw.text((x+10,4),(baseline_title,challenger_title)[n],fill='white',font=title)
            draw.text((x+10,29),'TH07 retail Normal Reimu A | Native camera | 1x',fill='#a6c3ce',font=small)
            end=s['times'][-1]+.07
            if t<1 or t>=end+1:
                source='full-opening' if t<1 else ('native-continue' if t<end+2 else 'settled-scorecard')
                canvas.paste(s[source],(x,52))
                continue
            j=min(len(s['times'])-1,max(0,int(np.searchsorted(s['times'],t-1,side='right'))-1))
            img=Image.fromarray(s['frames'][j]).resize((288,336),Image.Resampling.NEAREST)
            canvas.paste(img,(x,52));a=s['action'][j];r=s['controls'][j]
            label=(f"Stage {s['stages'][j]}\nNative tick {s['ticks'][j]}\n\nSpares    {r['spares_hud']}\nBombs    {r['bombs_hud']}\n\nMove      {a[0]}\nFocus     {a[1]}\nShoot     {a[2]}\nBomb      {a[3]}")
            draw.multiline_text((x+300,90),label,fill='#e6edf0',font=body,spacing=6)
        writer.stdin.write(canvas.tobytes())
    writer.stdin.close()
    if writer.wait()!=0:raise RuntimeError('Film encode failed')
    subprocess.run([ffmpeg,'-v','error','-i',str(out),'-f','null','-'],check=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'movement', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--baseline-title', default='Frozen parent')
    parser.add_argument('--challenger-title', default='Movement head SFT')
    options = parser.parse_args()
    run(options.parent, options.movement, options.out, options.baseline_title, options.challenger_title)
