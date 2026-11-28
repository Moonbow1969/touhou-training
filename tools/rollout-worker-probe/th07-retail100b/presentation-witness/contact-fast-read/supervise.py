"""Advance only from a closed, prospectively qualified two-host original pilot."""
from pathlib import Path
import json,subprocess,sys,time
HERE=Path(__file__).resolve().parent
root=Path.cwd()/'outputs/touhou-vision-261126'
def invoke(*args):
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True)
def main():
    pilot=root/'th07-ordinary-contact-fast-read-pilot'
    end=time.monotonic()+900
    while not all((pilot/'raw'/f'{seed}-parent'/'display-custody.json').is_file() for seed in (21770637,21770638)):
        if time.monotonic()>end:raise TimeoutError('Pilot incomplete')
        time.sleep(2)
    invoke(HERE/'join.py',pilot)
    if not json.loads((pilot/'pilot-gate.json').read_bytes())['both_exact']:
        print('Qualified extension gate false; preserving both outcomes',flush=True);return
    ext=root/'th07-ordinary-contact-fast-read-extension'
    p=subprocess.run([sys.executable,str(HERE/'run.py'),'extension','prepare'],capture_output=True,text=True,check=True)
    digest=p.stdout.strip().splitlines()[-1]; print('extension preregistered',digest,flush=True)
    invoke(HERE/'run.py','extension','launch',digest)
    invoke(HERE/'run.py','extension','collect',digest)
    invoke(HERE/'join.py',ext)
if __name__=='__main__':main()
