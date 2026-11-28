"""Produce an opt-in policy-controller source for future wide-band rosters. No live dispatch."""
import argparse,hashlib
from pathlib import Path
POLICY_SOURCE="d4307f337cf072ee16d5acc944e2f48023ba419d484a7b062a1f00eb96e45571"
def generate(base,target):
    buf=base.read_bytes(); assert hashlib.sha256(buf).hexdigest()==POLICY_SOURCE
    s=buf.decode("utf-8-sig")
    def patch(old,new):
        nonlocal s
        assert s.count(old)==1,old;s=s.replace(old,new)
    patch("from route_contract import load_contract","from route_contract import load_contract\nfrom phase_clock import FirstStableClock")
    patch('spec=load_contract(plan,arm)','''spec=load_contract(plan,arm)
clock_selector=FirstStableClock(*plan["prospective_band"]) if arm=="prefix" else None''')
    patch('''        if arm=="prefix" and t in plan["anchor_ticks"]:
            try:validate(ph,row); eligible=True
            except ValueError:eligible=False
            if eligible:''','''        if arm=="prefix":
            status=clock_selector.observe(row)
            if status in ("wait","anchor","no-anchor"):
                with (out/"candidate-eligibility.ndjson").open("a") as audit:
                    print(json.dumps(clock_selector.candidate_log[-1]),file=audit,flush=True)
            if status=="anchor":''')
    patch('if arm=="prefix" and t>=max(plan["anchor_ticks"]):','if arm=="prefix" and status=="no-anchor":')
    compile(s,"future_band_policy.py","exec");target.write_bytes(s.encode("utf8"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("existing",type=Path);p.add_argument("output",type=Path);a=p.parse_args();generate(a.existing,a.output)
