"""Write a host-scoped preference tensor containing one image per qualified ordinary TRAIN credit."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
def sha(p):
    with p.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()
def run(root):
    book=json.loads((root/"host-intake.json").read_bytes());records=[];images=[];ids=[];ticks=[];safety=[];events=[];offsets=[];preferences=[];natural=[]
    for row in book["sources"]:
        d=root/str(row["seed"]); receipt=d/"physical-native-check.json"
        if not receipt.exists():continue
        report=json.loads(receipt.read_bytes())
        if not report["qualified"]:continue
        pilot=json.loads((d/"case-directions.json").read_bytes())
        assert pilot["all_physical_controls_qualified"] and report["anchor_rgb_sha256"]==sha(d/"anchor-rgb96.bin")
        cells=[[report["branches"][f"s{s}-d{i}"] for i in range(9)] for s in range(2)]
        sign=np.zeros((9,9),np.int8)
        for hi,lo in report["direction_preferences"]:sign[hi,lo]=1;sign[lo,hi]=-1
        events.append([[not v["horizon_censored"] for v in stream] for stream in cells])
        offsets.append([[v["contact_or_right_censor_ticks"] for v in stream] for stream in cells])
        safety.append([[v["eligible_for_direction_comparison"] for v in stream] for stream in cells]);preferences.append(sign)
        natural.append([report["branches"][f"s{s}-free"]["contact_or_right_censor_ticks"] for s in range(2)])
        ticks.append(report["anchor_tick"]);ids.append(row["seed"]);images.append(np.fromfile(d/"anchor-rgb96.bin",np.uint8).reshape(3,112,96))
        records.append({"seed":row["seed"],"native_source_sha256":pilot["case_sha256"],"exact_actor_sha256":json.loads((d/"registration.json").read_bytes())["pure_visual_parent_sha256"],"camera_sha256":report["anchor_rgb_sha256"],"qualified_receipt_sha256":sha(receipt),"usable_pairs":len(report["direction_preferences"])})
    path=root/"qualified-route-anchors.npz"
    np.savez_compressed(path,rgb=np.asarray(images,np.uint8).reshape(-1,3,112,96),source=np.array(ids,np.int32),native_tick=np.array(ticks,np.int32),first_contact_or_censor=np.array(offsets,np.int16).reshape(-1,2,9),contact_observed=np.asarray(events,bool).reshape(-1,2,9),safe_comparison=np.asarray(safety,bool).reshape(-1,2,9),direction_preference=np.asarray(preferences,np.int8).reshape(-1,9,9),natural_contact_or_censor=np.asarray(natural,np.int16).reshape(-1,2))
    meta={"central_plan_sha256":book["immutable_plan"],"host":book["actual_host"],"rows":len(records),"records":records,"artifact_sha256":sha(path),"source_count_in_role_ledger":len(book["sources"]),"cross_host_identity":"Keep as distinct source from all other original game RNGs. Split and bootstrap by whole source group.","model_input":"rgb only, planar uint8 CHW from the original anchor; native_tick and source are audit metadata.","labels":"first_contact_or_censor in native ticks; contact_observed disambiguates H160. direction_preference is int8 +1 for a safely longer-surviving row action over column action on BOTH independent streams; -1 inverse; 0 unknown/no preference. Comparisons from the same source are dependent."}
    (root/"qualified-route-anchors.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(len(records),sum(x["usable_pairs"] for x in records),sha(path))
if __name__=="__main__":run(Path(sys.argv[1]))
