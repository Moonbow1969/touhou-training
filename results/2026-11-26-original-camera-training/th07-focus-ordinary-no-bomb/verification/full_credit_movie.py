"""Render the enrolled policy's complete 15-decision/s original camera tape."""
import io,tarfile,sys,json,subprocess
from pathlib import Path
import imageio_ffmpeg,numpy as np
from PIL import Image,ImageDraw,ImageFont
p=Path(sys.argv[1])
with tarfile.open(p/"no-anchor-source.tgz") as t:
    tape=np.frombuffer(t.extractfile("prefix/cameras.bin").read(),np.uint8).reshape(-1,14008)
    rows=[json.loads(r) for r in t.extractfile("prefix/decisions.ndjson").read().splitlines()]
assert len(rows)==len(tape)+1 and rows[-1]["kind"]==2
font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",14)
small=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",12)
width,height=256,302
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","256x302","-r","15","-i","-","-an","-c:v","libx264","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(p/"complete-ordinary-original-camera.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
    for i,packet in enumerate(tape):
        r=rows[i]; row=r["phase_pair"][1]
        image=Image.fromarray(packet[:10752].reshape(112,96),"L").convert("RGB").resize((192,224),Image.Resampling.NEAREST)
        panel=Image.new("RGB",(width,height),(16,21,24));d=ImageDraw.Draw(panel);panel.paste(image,(32,30))
        d.text((10,7),"TH07 retail   |   Normal Reimu A",font=font,fill="white")
        d.text((10,260),f'Stage 1  ·  native tick {r["tick"]}  ·  {r["spares"]} spare  {r["bombs"]} Bomb',font=small,fill="#e7f1f4")
        d.text((10,280),f'Sampled move {r["sampled"][0]}   Focus {r["sampled"][1]}   Shoot {r["sampled"][2]}   Bomb {r["sampled"][3]}',font=small,fill="#b6cbcb")
        process.stdin.write(panel.tobytes())
    leg=Image.new("RGB",(width,height),(16,21,24));d=ImageDraw.Draw(leg);d.text((12,105),"Original Game Over",font=font,fill="white");d.text((12,135),f'Native endpoint tick {rows[-1]["tick"]}',font=small,fill="#cdd");d.text((12,158),"Zero continues",font=small,fill="#cdd")
    for _ in range(15):process.stdin.write(leg.tobytes())
    process.stdin.close()
    assert process.wait()==0
