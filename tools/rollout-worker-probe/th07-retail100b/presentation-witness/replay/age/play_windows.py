import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from PIL import Image

p=Path.cwd();raw=p/"raw";tools=p/"tools";plan=json.loads((p/"registration.json").read_text())
image=plan["image"];name="th07-replay-ages-window-"+str(plan["source_id"]);cpus=",".join(map(str,plan["cpus"]))
def dc(*args,**kw):return subprocess.run(["docker",*map(str,args)],check=True,timeout=70,**kw)
def command(*args):return dc("exec",name,*args)
def picture(tag):command("scrot","-o","/capture/"+tag+".png")
def press(key):
    with (raw/"menu-inputs.log").open("a") as f:print(time.monotonic_ns(),key,file=f)
    command("sh","-ec",f"xdotool keydown {key}; sleep .12; xdotool keyup {key}; sleep .48")
def sig(path):
    arr=np.asarray(Image.open(path).convert("L").crop((15,50,399,160)).resize((100,32)),np.float32).ravel()
    return arr-arr.mean()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(raw/"th7_01.rpy")==plan["replay_sha256"]
windows=plan["paired_windows"]
for win in windows:
    (raw/win["folder"]).mkdir(exist_ok=False)
try:
    dc("run","-d","--rm","--name",name,"--network","none","--cpuset-cpus",cpus,"--cpus","2","--memory","1700m","--pids-limit","300","--cap-add","SYS_PTRACE","--tmpfs","/tmp:rw,exec,size=1250m",
       "-v",f"{p}/input/th07.exe:/input/th07.exe:ro","-v",f"{p}/input/th07.dat:/input/th07.dat:ro","-v",f"{tools}:/tool:ro","-v",f"{raw}:/capture","-e","DISPLAY=:73","--entrypoint","sh",image,"/tool/start.sh")
    for i in range(180):
        if (raw/"window").is_file():break
        time.sleep(.3)
    else: raise RuntimeError("Actual th07.exe window did not map")
    w=(raw/"window").read_text().strip()
    command("xdotool","windowfocus",w)
    ref=sig(tools/"title-ref.png")
    for i in range(60):
        picture("title");v=sig(raw/"title.png")
        if float(v@ref/(np.linalg.norm(v)*np.linalg.norm(ref)))>.87:break
        time.sleep(.25)
    else:raise RuntimeError("Original replay menu failed fixed title comparison")
    time.sleep(1.5)
    press("Down");press("Down");picture("replay-selected");press("z");picture("source-list")
    press("z");picture("stage-selector");press("z");picture("playback-mode")
    command("sh","-ec", 'export PULSE_SERVER=unix:/tmp/native-pulse; pactl list short sinks >/capture/audio-sinks.txt; pactl list short sink-inputs >/capture/audio-streams.txt')
    for win in windows:
        folder=win["folder"];first=win["first"];arm=first-12
        assert folder in ("early", "mid", "replay") and first in (132,2196)
        cmd=f'cd /capture/{folder}; win=$(cat /capture/window); pid=$(xdotool getwindowpid "$win"); for i in $(seq 1 4200); do test ! -e display-start.native || break; sleep .02; done; test -e display-start.native && /tool/replay-shadow "$win" 7000 traffic.csv "$pid" replay {arm} >display.log 2>&1; echo $? >display.exit'
        dc("exec","-d",name,"sh","-c",cmd)
        dc("exec","-d",name,"sh","-c",f"cd /capture/{folder}; /tool/replay-reader {first} >reader.log 2>&1; echo $? >reader.exit")
    press("z")  # Last UI confirmation, genuine replay controls every gameplay word.
    picture("opening")
    for i in range(800):
        if all((raw/win["folder"]/(n+".exit")).is_file() for win in windows for n in ("reader","display")):break
        time.sleep(.12)
    else:raise RuntimeError("Bounded original observation expired")
    picture("after-window")
    print("original replay capture done",flush=True)
finally:
    dc("stop","-t","1",name)
