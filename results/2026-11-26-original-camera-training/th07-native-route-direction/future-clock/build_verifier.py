"""Bind all prefix candidates to their actual chronological bytes before passing the original physical checker."""
import argparse,hashlib
from pathlib import Path
EXPECTED="01dfbff23ae663f8240fc69ecd29282b36df1cfe7db7412bc7f0bd0414b8cf9e"
def build(source,out):
    data=source.read_bytes();assert hashlib.sha256(data).hexdigest()==EXPECTED
    s=data.decode()
    old="    require(plan['parent_plan_sha256']==EXPECTED and plan['role']=='train' and start in (2200,3200),'registration')"
    new="""    require(plan['parent_plan_sha256']==EXPECTED and plan['role']=='train','physical registration lineage')
    require(digest(s.read('registration.json'))==expected_registration_sha256,'unrecognized signed future enrollment')
    require(plan.get('selector_sha256')=='4762c72e276de9d0f9971097eb254d5b4746c885f2c68a0ee99b9900845099c6','selector code binding')
    selector=FirstStableClock(*plan['prospective_band'])"""
    assert old in s;s=s.replace(old,new)
    s=s.replace("def inspect(source,reforward=None):","def inspect(source,expected_registration_sha256,reforward=None):")
    s=s.replace("from stock_gate import validate","from stock_gate import validate\nfrom phase_clock import FirstStableClock")
    old="    result=dict(seed=seed,role='train',physical_prefix_observed=len(prefix),"
    new="""    for row in prefix:
        result_of_clock=selector.observe(row)
        if result_of_clock in ('anchor','no-anchor','original-terminal'):break
    logged=[json.loads(l) for l in s.read('prefix/candidate-eligibility.ndjson').splitlines()] if s.present('prefix/candidate-eligibility.ndjson') else []
    require(selector.candidate_log==logged,'recorded candidate evidence differs from source')
    require((selector.selected_tick is not None)==s.present('pivot.json'),'actual snapshot differs from the first eligible original tick')
    start=selector.selected_tick
    result=dict(seed=seed,role='train',prospective_band=plan['prospective_band'],checked_candidate_count=len(logged),physical_prefix_observed=len(prefix),"""
    assert old in s;s=s.replace(old,new)
    s=s.replace("cli.add_argument('--reforward',type=Path);","cli.add_argument('--reforward',type=Path);cli.add_argument('--registration-sha256',required=True);")
    s=s.replace("result=inspect(a.source,a.reforward);","result=inspect(a.source,a.registration_sha256,a.reforward);")
    compile(s,"verify_windowed.py","exec");out.write_bytes(s.encode())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("out",type=Path);a=p.parse_args();build(a.source,a.out)
