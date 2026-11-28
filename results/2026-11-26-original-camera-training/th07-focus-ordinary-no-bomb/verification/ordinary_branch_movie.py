"""Render the exact grayscale policy images and separately archived original HP counter."""
from pathlib import Path
import argparse,csv,io,json,subprocess,tarfile
import imageio_ffmpeg,numpy as np
from PIL import Image,ImageDraw,ImageFont

def render(case):
    report=json.loads((case/"original-result.json").read_bytes())
    arms=report["branch_order"]; sources=[]
    with tarfile.open(case/"native-four-branches.tar.gz") as t:
        for arm in arms:
            frames=np.frombuffer(t.extractfile(arm+"/cameras.bin").read(),np.uint8).reshape(-1,14008)[:,:10752].reshape(-1,112,96)
            rows=[json.loads(q) for q in t.extractfile(arm+"/decisions.ndjson").read().splitlines()]
            with tarfile.open(fileobj=io.BytesIO(t.extractfile(arm+"/raw.tgz").read())) as native:
                n=next(k for k in native.getmembers() if k.name.removeprefix("./")=="health.csv")
                hp={int(s[0]):int(s[2]) for s in csv.reader(io.StringIO(native.extractfile(n).read().decode()))}
            sources.append((frames,rows,hp))
    width,height=816,326
    target=case/"ordinary-letty-four-branches.mp4"
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}","-r","15","-i","-","-an","-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",15)
    small=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",13)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
        for i in range(max(len(f[0]) for f in sources)):
            panel=Image.new("RGB",(width,height),(19,22,25));draw=ImageDraw.Draw(panel)
            for col,(arm,(frame,rows,hp)) in enumerate(zip(arms,sources)):
                j=min(i,len(frame)-1); origin=col*204+6
                panel.paste(Image.fromarray(frame[j],"L").convert("RGB").resize((192,224),Image.Resampling.NEAREST),(origin,32))
                row=rows[j];phase=row["phase_pair"][1]
                draw.text((origin,8),arm.replace("-"," ").title(),font=font,fill="#ffffff")
                draw.text((origin,259),f'Tick {row["tick"]}   HP {hp.get(row["tick"],"?")}',font=small,fill="#ffffff")
                draw.text((origin,279),f'{phase["lives"]} spare  {phase["bombs"]} Bomb   Focus {int(bool(row.get("applied_mask",row["word"]) & 4))}',font=small,fill="#aac5cd")
            draw.text((6,304),"Normal ordinary Game Start | Four native ticks per decision | Natural branches stop on original contact at tick 6402",font=small,fill="#f2d58b")
            process.stdin.write(panel.tobytes())
        process.stdin.close()
        if process.wait():raise RuntimeError("video encode failed")
    print(target)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("case",type=Path)
    render(p.parse_args().case)
