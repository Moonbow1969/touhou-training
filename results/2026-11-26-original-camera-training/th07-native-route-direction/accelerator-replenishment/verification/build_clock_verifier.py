"""Build the original physical checker with an exact, signed supplemental clock admission."""
from pathlib import Path
import hashlib,json,sys
def digest(b):return hashlib.sha256(b).hexdigest()
w=Path(__file__).resolve().parent
shared=w.parents[3]/"work/th07-route-scientific"
sys.path.insert(0,str(shared))
original=shared/"verify_route.py"
assert digest(original.read_bytes())=="01dfbff23ae663f8240fc69ecd29282b36df1cfe7db7412bc7f0bd0414b8cf9e"
src=original.read_text()
old="    require(plan['parent_plan_sha256']==EXPECTED and plan['role']=='train' and start in (2200,3200),'registration')"
new="""    permitted=(start in (2200,3200))
    registered={21772133:'ada2f79668ed29c514db6e1fe145ff9825011d477156feab31d03078e25318ed',21772137:'72e9df5134d0a039d4c9e50fc716e0fab3fc036453171c3e6cdb727861236bc9',21772141:'7a57cbdba3f0d8096ff8cd370f2439914a72326354fa43c72bd25f89da0df091'}
    if seed in registered:
        permitted=(start==2912 and plan['anchor_ticks']==[2912] and digest(s.read('registration.json'))==registered[seed] and plan.get('supplemental_plan_sha256')=='27e8fb25237824d56fb360d44fbd743cc7ae28f1f5abe0cfb1c8c9656cb65a1f' and plan.get('clock_amendment_sha256')=='d10e09f8ea535768d11b7fc147fe8296852c1e04b9118abff4cb38bff28a6f99')
    require(plan['parent_plan_sha256']==EXPECTED and plan['role']=='train' and permitted,'registration')"""
assert src.count(old)==1
body=src.replace(old,new)
if __name__=='__main__':
    out=w/"verify_clock_receipt.py";out.write_text(body,encoding="utf8",newline="\n");print(digest(out.read_bytes()))
