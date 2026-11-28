from pathlib import Path
import io,json,tarfile,sys
from compare_prefix import compare
p=Path(sys.argv[1])
def witnesses(t,arm):
    with tarfile.open(fileobj=io.BytesIO(t.extractfile(arm+'/raw.tgz').read())) as s:
        return tuple(s.extractfile('./'+n).read() for n in ['phase-native.bin','practice-record-prefix.bin'])
with tarfile.open(p) as t:
    print([n for n in t.getnames() if ('fixed-tape' in n) and n.endswith('raw.tgz')])
    a=witnesses(t,'s0-free');b=witnesses(t,next(n.split('/')[0] for n in t.getnames() if ('fixed-tape' in n) and n.endswith('raw.tgz')))
for lo,hi in [(4,2200),(2200,2360)]:
    r=compare(a,b,lo,hi);print(lo,hi,r['stable'],r['matched'],r['failures'][:3])
    assert r['qualified']
x=bytearray(b[1]);x[44+4*2210]^=4
assert compare(a,(b[0],bytes(x)),2200,2360)['failures'][0]['tick']==2210

