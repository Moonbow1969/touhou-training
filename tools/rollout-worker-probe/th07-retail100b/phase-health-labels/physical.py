import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from PIL import Image

p=Path.cwd();raw=p/"raw";tools=p/"tools";plan=json.loads((p/"registration.json").read_text())
image=plan["image"];name="th07-original-phase-audit-"+str(plan["source_id"]);cpus=",".join(map(str,plan["cpus"]))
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
raw.joinpath("replay").mkdir(exist_ok=False)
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
    dc("exec","-d",name,"sh","-c",'cd /capture/replay; win=$(cat /capture/window); pid=$(xdotool getwindowpid "$win"); /tool/phase-reader "$pid" "$win" '+str(plan['terminal'])+' >reader.log 2>&1; echo $? >reader.exit')
    for i in range(120):
        if (raw/"replay/reader.ready").is_file():break
        if (raw/"replay/reader.exit").is_file():raise RuntimeError("Original replay sensor failed prior to start")
        time.sleep(.025)
    else:raise RuntimeError("Missing reader-ready acknowledgment")
    press("z")
    picture("opening")
    for i in range(1650):
        if (raw/"replay/reader.exit").is_file():break
        time.sleep(.15)
    else:raise TimeoutError("Original fixed replay window expired")
    picture("after-window")
    if (raw/"replay/reader.exit").read_text().strip()!="0":raise RuntimeError("Original replay reader failed")
    print("Original replay observation complete",flush=True)
finally:
    dc("stop","-t","1",name)
