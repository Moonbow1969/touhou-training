"""Revalidate every central and remote source member before exact A183-only QMP shutdown."""
from pathlib import Path
import json,sys,shlex,hashlib,tarfile,re,subprocess
w=Path(__file__).resolve().parent;repo=w.parents[3];out=repo/'outputs/touhou-vision-261126/th07-ordinary-t4-full-credit-pilot-21772183'
sys.path.insert(0,str(w.parent/'ordinary-no-bomb-series'));from series import remote
f=out/'actual-ordinary-evidence.tgz';j=json.loads((out/'whole-credit-audit.json').read_bytes())
def sha(p):
    with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
assert sha(f)==j['source_sha256'] and j['native_terminal_proved'] and j['eligible']
v=(w/'vm.private.txt').read_text().strip();assert re.fullmatch(r'/var/tmp/toho-th07-branch-wh2\.[A-Za-z0-9]{8}',v)
files={}
with tarfile.open(f) as z:
    for member in z.getmembers():
        if not member.isfile():continue
        n=member.name.removeprefix('./');p=out/'source'/n
        if not re.fullmatch(r'[A-Za-z0-9._/-]+',n) or '..' in Path(n).parts:raise ValueError('invalid source path')
        with z.extractfile(member) as src:h=hashlib.file_digest(src,'sha256').hexdigest()
        assert sha(p)==h;files[n]=h
text=remote('cd '+v+'/focus && sha256sum -- '+' '.join(shlex.quote(n) for n in files)).decode()
assert {line.split(None,1)[1].strip():line.split()[0] for line in text.splitlines()}==files
print('original verified across independently read host and each file',len(files),flush=True)
res=json.loads(remote('set -eu; cd '+v+'; test ! -e close-183.py; cat >close-183.py; python3 close-183.py '+v+' 21772183 '+j['source_sha256'],(w/'close_183.py').read_bytes()))
res.update(archive_members_rehashed=len(files),checked_raw_sha256=j['source_sha256'])
(out/'scoped-cold-reopen.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
