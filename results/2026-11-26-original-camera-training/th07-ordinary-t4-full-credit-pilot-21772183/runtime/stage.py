"""Bind the second and final authorized independent original prior to Game Start."""
from pathlib import Path
import json,hashlib
w=Path(__file__).resolve().parent;old=w.parent/'ordinary-anchor-21772181';data=w.parents[3]/'outputs/touhou-vision-261126';o=data/'th07-ordinary-t4-full-credit-pilot-21772183';o.mkdir(exist_ok=True)
p=json.loads((data/'th07-ordinary-t4-full-credit-pilot-21772181/registration.json').read_bytes())
p.update(seed=21772183,port=24461,study='A183 second independent cold ordinary original full credit with one t4 snapshot',previous_source=21772181,quota='Second of two total TRAIN acquisition feasibility credits. No selection from A181 near-contact reconstruction results.')
blob=(json.dumps(p,indent=2)+'\n').encode();out=o/'registration.json'
if out.exists():assert out.read_bytes()==blob
else:out.write_bytes(blob)
digest=hashlib.sha256(blob).hexdigest()
for f in old.iterdir():
    if not f.is_file() or f.suffix not in ('.py','.sh','.h','.c') or f.name in ('build.py','make_dispatch.py'):continue
    c=f.read_text().replace('21772181','21772183').replace('branch-wh1','branch-wh2').replace('whole21772183-','whole21772183-').replace('24460','24461').replace('a5cdf0913084a2079d8a958e5331a4b786bbc62f12f4cfd7210b73e82d4043eb',digest)
    (w/f.name).write_text(c,encoding='utf8',newline='\n')
print(digest)
