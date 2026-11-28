import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from PIL import Image

p=Path.cwd();raw=p/"raw";tools=p/"tools";plan=json.loads((p/"registration.json").read_text())
image=plan["image"];name="th07-paired-replay-"+str(plan["source_id"]);cpus=",".join(map(str,plan["cpus"]))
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
    dc("exec","-d",name,"sh","-c",'cd /capture/replay; win=$(cat /capture/window); pid=$(xdotool getwindowpid "$win"); /tool/replay-shadow "$win" 11000 traffic.csv "$pid" replay 128 >display.log 2>&1; echo $? >display.exit')
    for i in range(50):
        if (raw/"replay/render-witness.ready").is_file():break
        if (raw/"replay/display.exit").exists():raise RuntimeError("Display observer failed with "+(raw/"replay/display.exit").read_text())
        time.sleep(.03)
    else:raise RuntimeError("Display observer did not initialize")
    dc("exec","-d",name,"sh","-c","cd /capture/replay; /tool/replay-reader >reader.log 2>&1; echo $? >reader.exit")
    press("z")  # Last UI confirmation, genuine replay controls every gameplay word.
    picture("opening")
    for i in range(220):
        if all((raw/("replay/"+n+".exit")).is_file() for n in ("reader","display")):break
        time.sleep(.12)
    else:raise RuntimeError("Bounded original observation expired")
    picture("after-window")
    print("original replay capture done",flush=True)
finally:
    dc("stop","-t","1",name)
