"""Independently bind the native control tape, replay flags, observations, and same-command physical duplicate."""
import argparse,csv,hashlib,io,json,tarfile
from pathlib import Path
import numpy as np
FLAGS=("tick","stageclock","word","previous","slot_event","lives","bombs","misses","power","state","respawn_countdown","border","bomb_active","supervisor","boss_present","active","spell_index","boss_sub","callback_life","callback_tick","callback_sub","x_bits","y_bits")
def sha(data): return hashlib.sha256(data).hexdigest()
def player_xy(v): return [float(n) for n in np.asarray(v,dtype="<i4").view("<f4")]
def run(case):
    evidence=case/"native-five-branches.tar.gz"
    reg=json.loads((case/"registration.json").read_bytes())
    report=json.loads((case/"original-result.json").read_bytes())
    packs={};result={};dupe={}
    with tarfile.open(evidence) as f:
        def book(arm):
            rows=[json.loads(line) for line in f.extractfile(arm+"/decisions.ndjson").read().splitlines()]
            pixels=np.frombuffer(f.extractfile(arm+"/cameras.bin").read(),np.uint8).reshape(-1,46272)
            obs=[q for q in rows if "camera_sha256" in q]; assert len(pixels)==len(obs)
            for q,p in zip(obs,pixels):
                assert q["camera_sha256"]==sha(p[:13824]) and q["rgb_sha256"]==sha(p[13824:46080])
            return rows,pixels
        pre,pre_cam=book("prefix")
        start=pre[-1]["tick"]
        for arm in reg["branch_order"]:
            rows,camera=book(arm)
            with tarfile.open(fileobj=io.BytesIO(f.extractfile(arm+"/raw.tgz").read())) as nf:
                members={q.name.removeprefix("./"):q for q in nf.getmembers()}
                def get(k): return nf.extractfile(members[k]).read()
                native=np.frombuffer(get("phase-native.bin"),"<i4").reshape(-1,25)
                record_buf=get("practice-record-prefix.bin")
                record=np.frombuffer(record_buf[44:],"<u2").reshape(-1,2)
                src=list(csv.DictReader(io.StringIO(get("native-input.csv").decode())))
                assert all(x["rank"]=="1" and x["shot"]=="0" and x["continues"]=="0" for x in src)
                assert get("restored-original-rgb.bin")==camera[0,13824:46080].tobytes()
                assert get("restored-original-gray.bin")==camera[0,:10752].tobytes()
            choices=[q for q in rows if "applied_mask" in q];end=rows[-1]["tick"]
            complete=[q for q in choices if q["tick"]+4<=end]
            def windows(qs):return sum(len(record[q["tick"]+1:q["tick"]+5])==4 and bool(np.all(record[q["tick"]+1:q["tick"]+5,0]==q["applied_mask"])) for q in qs)
            ev=np.flatnonzero(record[start+1:end+1,1]&2)+start+1
            cuts=np.arange(start,end+1)
            known=(native[cuts,23]==1)&(native[cuts,24]==0)
            xy0=player_xy(native[start,21:23]);xy1=player_xy(native[end,21:23])
            tg=[q["tick"] for q in choices if q["tick"]<start+16]
            result[arm]={"progress_native_ticks":end-start,"first_contact_tick":int(ev[0]) if len(ev) else None,"endpoint":rows[-1].get("endpoint",rows[-1]["kind"]),
                "prefix_exact":windows([q for q in pre if "applied_mask" in q]),"prefix_actions":len(pre)-1,"actual_window_count":len(complete),"exact_native_windows":windows(complete),
                "actual_bomb_key_ticks":int(np.count_nonzero(record[start+1:end+1,0]&2)),"active_bomb_rows":int(np.count_nonzero(native[cuts[known],12])),
                "native_ground_truth_read_rows":int(known.sum()),"native_tick_rows_requested":len(cuts),"initial_xy":xy0,"last_xy":xy1,
                "first_four_issued_masks":[q["applied_mask"] for q in choices if q["tick"] in tg],
                "first_four_executed_directions":[((q["applied_mask"]&32!=0)-(q["applied_mask"]&16!=0)+1)*3+((q["applied_mask"]&128!=0)-(q["applied_mask"]&64!=0)+1) for q in choices if q["tick"] in tg],
                "original_stock_at_end":native[end,[5,6,7,8,9]].tolist(),"stage_record_sha256":sha(record_buf),
                "anchor_gray_sha256":sha(camera[0,:10752]),"anchor_rgb_sha256":sha(camera[0,13824:46080]),
                "gray_vs_rgb_luma_MAE_255":round(float(np.abs(camera[:,:10752].astype(float)-np.einsum("icp,c->ip",camera[:,13824:46080].reshape(-1,3,10752),np.array([.299,.587,.114]))).mean()),4),
                "last_ns_minus_first_ns":rows[-1]["ns"]-rows[0]["ns"]}
            packs[arm]=(rows,camera,record,native)
    r0,p0,s0,n0=packs["natural"];r1,p1,s1,n1=packs["fixed-natural-tape"]
    end=min(r0[-1]["tick"],r1[-1]["tick"]);idx=np.arange(start,end+1)
    k0=(n0[idx,23]==1)&(n0[idx,24]==0);k1=(n1[idx,23]==1)&(n1[idx,24]==0)
    same=k0&k1;agree=np.all(n0[idx,:23]==n1[idx,:23],axis=1)
    count=min(len(p0),len(p1));byte=lambda u,v,lo,hi:np.all(u[:count,lo:hi]==v[:count,lo:hi],axis=1)
    equal_gray=byte(p0,p1,0,10752);equal_rgb=byte(p0,p1,13824,46080)
    dupe={"common_native_ticks":len(idx),"independently_stable_both":int(same.sum()),"all_23_native_fields_equal_on_stable_rows":int((agree&same).sum()),"native_disagreements":{name:idx[same&(n0[idx,j]!=n1[idx,j])].tolist() for j,name in enumerate(FLAGS) if np.any(same&(n0[idx,j]!=n1[idx,j]))},
        "original_record_word_event_identical":bool(np.array_equal(s0[idx],s1[idx])),"same_original_endpoint":r0[-1]["tick"]==r1[-1]["tick"] and result["natural"]["first_contact_tick"]==result["fixed-natural-tape"]["first_contact_tick"],
        "common_camera_frames":count,"exact_gray":int(equal_gray.sum()),"exact_rgb":int(equal_rgb.sum()),"differing_gray_at":[r0[j]["tick"] for j in np.flatnonzero(~equal_gray)],"differing_rgb_at":[r0[j]["tick"] for j in np.flatnonzero(~equal_rgb)]}
    dupe["every_tick_physical_and_input_exact"]=bool(np.all(same&agree) and dupe["original_record_word_event_identical"] and dupe["same_original_endpoint"])
    valid=bool(report["all_physical_arms_admitted"] and dupe["every_tick_physical_and_input_exact"] and all(q["prefix_exact"]==q["prefix_actions"] and q["actual_bomb_key_ticks"]==0 and q["actual_window_count"]==q["exact_native_windows"] for q in result.values()))
    res={"seed":reg["seed"],"role":"Engineering. One ordinary training source.","registration":sha((case/"registration.json").read_bytes()),"archive":sha(evidence.read_bytes()),"anchor":pre[-1],"prefix_native_actions":len(pre)-1,"branches":result,"determinism":dupe,"native_control_engineering_admission":valid,"strict_joint_pixel_agreement":dupe["exact_gray"]==dupe["exact_rgb"]==count,"scientific_training_labels":0}
    (case/"independent-mechanism-readout.json").write_text(json.dumps(res,indent=2)+"\n");print(json.dumps(res))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("case",type=Path);run(ap.parse_args().case)
