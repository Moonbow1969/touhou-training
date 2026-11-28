"""Release only hash-verified per-host ordinary originals, without game executables or data."""
import argparse,json,subprocess,zipfile
from pathlib import Path
from verify_retry_source import digest,load,save,require
REPO='Moonbow1969/touhou-training'
TAG='camera-training-2026-11-26'
def main(study):
    plan=load(study/'protocol.json')
    registry=[]
    for host in sorted({r['host'] for r in plan['lanes']}):
        rows=[r for r in plan['lanes'] if r['host']==host]
        name=f"{study.name}-{host}-originals.zip"
        pack=study/name
        if not pack.exists():
            temp=pack.with_suffix('.partial')
            with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
                z.write(study/'protocol.json','protocol.json')
                for lane in rows:
                    p=study/'raw'/f"{lane['seed']}-parent"
                    require((p/'source-transfer.json').is_file(),'incomplete physical source')
                    for f in sorted(p.rglob('*')):
                        if f.is_file():
                            require(f.suffix not in ('.exe','.dat','.ts'),'restricted asset')
                            z.write(f,f.relative_to(study))
                    results=study/'scores'/str(lane['seed'])
                    for f in sorted(results.iterdir()):
                        if f.is_file():z.write(f,f.relative_to(study))
            temp.replace(pack)
        query=f'.assets[] | select(.name=="{name}") | {{name,size,digest,url}}'
        def remote():
            o=subprocess.check_output(['gh','release','view',TAG,'--repo',REPO,'--json','assets','--jq',query],text=True)
            return json.loads(o) if o.strip() else None
        r=remote()
        if r is None:
            subprocess.run(['gh','release','upload',TAG,'--repo',REPO,str(pack)],check=True);r=remote()
        require(r['digest']=='sha256:'+digest(pack.read_bytes()) and r['size']==pack.stat().st_size,'released original digest')
        registry.append(dict(r,host=host,seeds=[x['seed'] for x in rows]))
    save(study/'released-originals.json',registry)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('study',type=Path);main(a.parse_args().study)
