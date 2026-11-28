"""Render the five original playfields captured from the same XImage as the actor."""
from pathlib import Path
import io,json,sys,tarfile,subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
def render(case):
    src=json.loads((case/"independent-mechanism-readout.json").read_bytes())
    order=["natural","move-left","move-right","move-up","fixed-natural-tape"];books=[]
    with tarfile.open(case/"native-five-branches.tar.gz") as f:
        for arm in order:
            rows=[json.loads(z) for z in f.extractfile(arm+"/decisions.ndjson").read().splitlines()]
            cams=np.frombuffer(f.extractfile(arm+"/cameras.bin").read(),np.uint8).reshape(-1,46272)[:,13824:46080].reshape(-1,3,112,96).transpose(0,2,3,1)
            books.append((arm,rows,cams))
    name=case/"ordinary-five-original-cameras.mp4";width,height=1000,314;font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",15)
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r","15","-i","-","-an","-c:v","libx264","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(name)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(max(len(cams) for _,_,cams in books)):
            im=Image.new("RGB",(width,height),(18,21,24));draw=ImageDraw.Draw(im)
            for j,(arm,rows,cams) in enumerate(books):
                ix=min(i,len(cams)-1);q=rows[ix];x=j*200+4
                draw.text((x,5),arm.replace("-"," ").title(),font=font,fill="white")
                im.paste(Image.fromarray(cams[ix]).resize((192,224),Image.Resampling.NEAREST),(x,28))
                move=q.get("applied_mask");draw.text((x,254),f'Original tick {q["tick"]}',font=font,fill="white")
                draw.text((x,275),f'Key {move if move is not None else "ended"}   {q["spares"]} spare / {q["bombs"]} Bomb',font=font,fill="#a2c6cf")
            draw.text((5,297),"Normal retail | Initial direction fixed for 16 ticks in three arms | Recorded 96 x 112 color camera, 15 decisions per second",font=font,fill="#edce87")
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError("ffmpeg failed")
    print(name)
if __name__=="__main__":render(Path(sys.argv[1]))
