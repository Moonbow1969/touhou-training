"""Exercise the proposed verifier using real archived physical trajectories, with an expressly synthetic registration."""
import json,hashlib,sys,tarfile
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(1,str(here.parent))
import verify_windowed as checker
from phase_clock import FirstStableClock
source=Path(sys.argv[1]);out=Path(sys.argv[2]);real=checker.Source(source)
base=real.json("registration.json");start=base["tick"]
plan={**base,"prospective_band":[start,start],"selector_sha256":hashlib.sha256((here/'phase_clock.py').read_bytes()).hexdigest(),"role":"train"}
meta=json.dumps(plan,indent=2).encode();sig=hashlib.sha256(meta).hexdigest()
selector=FirstStableClock(start,start);prefix,_=real.camera("prefix")
for row in prefix:selector.observe(row)
candidate=b'\n'.join(json.dumps(v).encode() for v in selector.candidate_log)+b'\n'
class SubstituteMetadata(checker.Source):
    def __init__(self,path):self.__dict__=real.__dict__.copy()
    def read(self,k):
        if k=='registration.json':return meta
        if k=='prefix/candidate-eligibility.ndjson':return candidate
        return super().read(k)
    def present(self,k):
        if k=='prefix/candidate-eligibility.ndjson':return True
        return super().present(k)
checker.Source=SubstituteMetadata
positive=checker.inspect(source,sig);assert positive['qualified'] and positive['checked_candidate_count']==1
previous=candidate; candidate=b''
try:checker.inspect(source,sig);raise AssertionError("missing evidence should fail")
except ValueError as exc:negative=str(exc)
out.write_text(json.dumps({"fixture_only":True,"source_seed":base['seed'],"actual_original_archive_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"synthetic_single_boundary_registered":[start,start],"all_21_existing_physical_arms_reproduced":positive["qualified"],"same_first_tick":positive["anchor_tick"]==start,"camera_artificially_changed":False,"missing_candidate_rejected":negative,"future_real_runtimes_launched":0},indent=2)+"\n",encoding="utf8")
