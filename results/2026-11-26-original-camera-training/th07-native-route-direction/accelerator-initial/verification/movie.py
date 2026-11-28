"""Render both sampled streams for the first enrolled, admitted original source."""
from pathlib import Path
import json,sys,tarfile,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
def render(root):
    index=json.loads((root/"host-intake.json").read_bytes())
    row=next(x for x in index["sources"] if x["status"]=="admitted")
    path=root/str(row["seed"]);audit=json.loads((path/"case-directions.json").read_bytes());t=audit["registered_anchor_tick"]
    roster={}
    with tarfile.open(path/"native-full-route.tgz") as a:
        for s in range(2):
            for d in range(9):
                name=f"s{s}-d{d}";pixels=np.frombuffer(a.extractfile(name+"/cameras.bin").read(),np.uint8).reshape(-1,46272)[:,13824:46080].reshape(-1,3,112,96).transpose(0,2,3,1)
                roster[s,d]=(pixels,audit["branch_receipts"][name])
    width,height=792,532
    target=root/f"first-qualified-{row['seed']}-two-streams.mp4"
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r","15","-i","-","-an","-c:v","libx264","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",14); small=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",12)
    directions=("up-left","up","up-right","left","neutral","right","down-left","down","down-right")
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for i in range(max(len(z[0]) for z in roster.values())):
            im=Image.new("RGB",(width,height),(17,21,25));draw=ImageDraw.Draw(im)
            for s in range(2):
                ox=s*396;draw.text((ox+5,5),f"Continuation stream {s} | anchor tick {t} | elapsed +{4*i}",font=font,fill="#e6d4ad")
                for d,name in enumerate(directions):
                    x=ox+(d%3)*131+5;y=(d//3)*153+29
                    frames,case=roster[s,d];j=min(len(frames)-1,i);hit=case["first_contact_tick"]
                    im.paste(Image.fromarray(frames[j]).resize((106,124),Image.Resampling.NEAREST),(x,y))
                    draw.text((x,y+124),name,font=small,fill="white")
                    cutoff=hit is not None and j==len(frames)-1
                    if cutoff:
                        draw.rectangle((x,y,x+103,y+15),fill="#822e3c")
                        draw.text((x+2,y),f'contact +{hit-t}',font=small,fill="white")
            draw.text((7,499),"Identical original state; forced movement for +0..16 ticks, then closed-loop visual policy. Ended arms retain the last recorded frame.",font=small,fill="#9dc0c6")
            draw.text((7,516),f"TH07 1.00b Normal Reimu A | ordinary Game Start source {row['seed']} | 15 original decisions per playback second",font=small,fill="#9dc0c6")
            p.stdin.write(im.tobytes())
        p.stdin.close()
        if p.wait():raise RuntimeError("ffmpeg failed")
    print(target)
if __name__=='__main__':render(Path(sys.argv[1]))
