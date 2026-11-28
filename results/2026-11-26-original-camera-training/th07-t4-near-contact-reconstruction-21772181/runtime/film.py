from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
d=Path(sys.argv[1]);f=d.parent/'th07-ordinary-t4-full-credit-pilot-21772181/source/credit'
cams=[np.memmap(folder/'cameras.bin',dtype='u1',mode='r').reshape(-1,46280)[:,13824:46080].reshape(-1,3,112,96).transpose(0,2,3,1) for folder in (f,d/'source')]
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','764x310','-framerate','5','-i','-','-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(d/'near-contact-original-comparison.mp4')]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
    for tick in range(2416,2561,4):
        i=(tick-4)//4;im=Image.new('RGB',(764,310),(15,23,27));draw=ImageDraw.Draw(im)
        diff=np.abs(cams[0][i].astype('i2')-cams[1][i].astype('i2')).max(2);black=np.zeros_like(diff);dd=np.stack([np.minimum(255,diff*6),black,black],axis=-1).astype('u1')
        draw.text((9,4),f'Original TH07   |   tick {tick}   |   first contact 2529   |   first miss 2544',font=font,fill='white')
        for j,(pix,label) in enumerate([(cams[0][i],'Live RGB'),(cams[1][i],'Reconstructed RGB'),(dd,'6x absolute difference')]):
            x=8+j*251;im.paste(Image.fromarray(pix).resize((202,236),Image.Resampling.NEAREST),(x,27));draw.text((x,265),label,font=small,fill='white')
        draw.text((9,286),f"Pivotal decision at 2496; changed pixels {int(np.count_nonzero(diff))}/10752. One-third real-time playback.",font=small,fill='#b6cdcf')
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():raise RuntimeError('ffmpeg')
