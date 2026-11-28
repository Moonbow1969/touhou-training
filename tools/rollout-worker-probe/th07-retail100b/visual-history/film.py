"""Compare the four actual policy cameras at exact original Stage 1 clocks."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def font(size):
    for p in (Path("C:/Windows/Fonts/segoeui.ttf"),Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        if p.is_file():return ImageFont.truetype(str(p),size)
    return ImageFont.load_default(size=size)
def run(root):
    cells=[]
    for seed in (21770911,21770912):
        for arm in ("current","wide"):
            folder=root/"raw"/f"{seed}-{arm}"
            v=json.loads((folder/"verified.json").read_bytes())
            with np.load(folder/"policy-trace.npz") as z:
                assert not v["stage2"] and (np.diff(z["native_tick"])>0).all()
                cells.append((seed,arm,v["stage1_native_ticks"],dict(zip(z["native_tick"],z["frames"],strict=True))))
    dst=root/"th07-wide-vs-current-native-cameras.mp4";ff=imageio_ffmpeg.get_ffmpeg_exe()
    proc=subprocess.Popen([ff,"-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","620x574","-framerate","16","-i","-","-c:v","libx264","-preset","fast","-pix_fmt","yuv420p","-crf","21","-movflags","+faststart",str(dst)],stdin=subprocess.PIPE)
    small=font(15);large=font(20)
    end=max(c[2] for c in cells)
    for t in range(4,end+25,24):
        canvas=Image.new("RGB",(620,574),"#142129");draw=ImageDraw.Draw(canvas)
        draw.text((16,8),"TH07 Normal  ·  Reimu A  ·  Actual policy cameras",font=large,fill="white")
        draw.text((16,38),f"Stage 1 tick {t:,}     |     Every 24 native ticks, displayed at 16 fps",font=small,fill="#c6d6d9")
        for j,(seed,arm,stop,frames) in enumerate(cells):
            x=16+(j%2)*300;y=66+(j//2)*250
            draw.text((x,y),f"{seed}   {arm.title()}",font=large,fill="#64c8dc" if arm=="current" else "#efb171")
            ox=x+44;oy=y+27
            draw.rectangle((ox,oy,ox+191,oy+219), fill="#080e13")
            if t in frames:
                # Preserve exact square pixel aspect of the 96×112 camera when fitted.
                im=Image.fromarray(frames[t]).resize((180,210),Image.Resampling.NEAREST)
                canvas.paste(im,(ox+6,oy+5))
            else:draw.text((ox+8,oy+85),f"Game Over at {stop:,}" if t>stop else "No exact camera",fill="white",font=small)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close();assert proc.wait()==0
    subprocess.run([ff,"-v","error","-i",str(dst),"-f","null","-"],check=True)
    (root/"film.json").write_text(json.dumps(dict(asset=dst.name,bytes=dst.stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),first_tick=4,sample_stride_original_ticks=24,video_fps=16,shown="Original raw 96 by 112 model grayscale at exact registered ticks. No nearest-frame substitution. Exhausted and uncovered windows identified."),indent=2)+"\n",encoding="utf8",newline="\n")
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path);run(a.parse_args().root)

