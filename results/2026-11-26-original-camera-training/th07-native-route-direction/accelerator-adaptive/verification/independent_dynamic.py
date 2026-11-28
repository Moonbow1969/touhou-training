"""Verify and publish one host's source group directly from its sealed original five-component wire."""
from pathlib import Path
import csv,tarfile,json,sys,io,hashlib
import numpy as np
def digest(b):return hashlib.sha256(b).hexdigest()
def obj(p):return json.loads(p.read_bytes())
def run(d):
    reg=obj(d/"registration.json"); closure=obj(d/"raw-closure.json");raw=d/"native-full-route.tgz"
    assert digest(raw.read_bytes())==closure["archive_sha256"]
    regsha=digest((d/"registration.json").read_bytes()); assert regsha==closure["registration_sha256"]
    cert={};repeats={}
    with tarfile.open(raw) as src:
        def get(n):return src.extractfile(n).read()
        def rows(path):return [json.loads(l) for l in get(path+"/decisions.ndjson").splitlines()]
        ini=json.loads(get("pivot.json"));start=ini["tick"]; assert reg["prospective_band"][0]<=start<=reg["prospective_band"][1]
        rgb=get("anchor-rgb.bin");assert len(rgb)==32256 and digest(rgb)==ini["rgb_sha256"]
        (d/"anchor-rgb96.bin").write_bytes(rgb)
        rf=json.loads(get("policy-reforward.json"));pre=rows("prefix");assert pre[-1]["tick"]==start
        since=(pre[-1]["ns"]-pre[0]["ns"])*1e-9
        for arm in reg["branch_order"]:
            spec=reg["branches"][arm]; tr=rows(arm);end=tr[-1]["tick"]; choices=[q for q in tr if "applied_mask" in q]
            cams=np.frombuffer(get(arm+"/cameras.bin"),np.uint8).reshape(-1,46272);obs=[q for q in tr if "rgb_sha256" in q]
            assert len(cams)==len(obs) and all(digest(c[:13824])==q["camera_sha256"] and digest(c[13824:46080])==q["rgb_sha256"] for c,q in zip(cams,obs))
            with tarfile.open(fileobj=io.BytesIO(get(arm+"/raw.tgz"))) as real:
                names={q.name.removeprefix("./"):q for q in real.getmembers()}
                def ng(n):return real.extractfile(names[n]).read()
                s=np.frombuffer(ng("practice-record-prefix.bin")[44:],"<u2").reshape(-1,2).copy()
                n=np.frombuffer(ng("phase-native.bin"),"<i4").reshape(-1,25)
                native=n[start:end+1].copy()
                att=ng("worker-exit.txt").decode().strip()
                observed_ref=ng("restored-original-gray.bin")==cams[0,:10752].tobytes() and ng("restored-original-rgb.bin")==rgb
                inp=list(csv.DictReader(io.StringIO(ng("native-input.csv").decode())))
                baseok=all(q["rank"]=="1" and q["shot"]=="0" and q["continues"]=="0" for q in inp)
            def check(seq):
                return sum(len(s[q["tick"]+1:q["tick"]+5])==4 and bool(np.all(s[q["tick"]+1:q["tick"]+5,0]==q["applied_mask"])) for q in seq)
            pchoices=[q for q in pre if "applied_mask" in q];pverified=check(pchoices);verified=check(choices)
            rtc=np.flatnonzero((s[start+1:end+1,1]&2)!=0)+start+1
            contact=int(rtc[0]) if len(rtc) else None
            cmds=[q["applied_mask"] for q in choices if q["tick"]<start+16]
            mv=[((v&32!=0)-(v&16!=0)+1)*3+((v&128!=0)-(v&64!=0)+1) for v in cmds]
            no_bomb=int(np.count_nonzero(s[start+1:end+1,0]&2))==0
            ok=bool(att=="0" and baseok and observed_ref and all(tr[0][key]==ini[key] for key in ("tick","rgb_sha256","camera_sha256","phase_pair","spares","bombs")) and pverified==len(pchoices) and len(choices)>0 and verified==len(choices) and no_bomb and rf[arm]["sampled_four_heads_reproduced"]==rf[arm]["issued_native_words_reproduced"]==len(choices) and (spec["kind"]!="direction" or all(m==spec["direction"] for m in mv)) and (tr[-1].get("endpoint")=="censored-original-contact" if contact is not None else tr[-1].get("endpoint")=="horizon") and (contact is not None or end-start==reg["horizon_ticks"]))
            cert[arm]=dict(native_admission=ok,sampling_seed=spec["sampling_seed"],priming_actions=len(pchoices),priming_verified=pverified,issued_actions=len(choices),native_windows_verified=verified,intervention_directions=mv,endpoint=tr[-1].get("endpoint"),endpoint_tick=end,first_contact_tick=contact,h160_first_contact_offset=None if contact is None else contact-start,branch_end_spares=tr[-1].get("spares"),branch_end_bombs=tr[-1].get("bombs"),no_actual_bomb_word=no_bomb,anchor_rephotographed_exact=observed_ref,observed_seconds=(tr[-1]["ns"]-tr[0]["ns"])*1e-9)
            if arm in ("s0-free","s0-fixed-tape"):
                repeats[arm]=(native,s[start:end+1],tr,cams)
        n0,s0,tr0,c0=repeats["s0-free"];n1,s1,tr1,c1=repeats["s0-fixed-tape"]
        common=min(len(n0),len(n1));known=np.all((n0[:common,23:]==[1,0])&(n1[:common,23:]==[1,0]),axis=1)
        equal=np.all(n0[:common,:23]==n1[:common,:23],axis=1)
        ct=min(len(c0),len(c1));g=np.all(c0[:ct,:10752]==c1[:ct,:10752],axis=1);cr=np.all(c0[:ct,13824:46080]==c1[:ct,13824:46080],axis=1)
        dup={"same_endpoint_tick_and_event":bool(len(n0)==len(n1) and cert["s0-free"]["first_contact_tick"]==cert["s0-fixed-tape"]["first_contact_tick"]),"common_ticks":common,"known_stable_native_tick_rows":int(known.sum()),"identical_all_23_fields_on_shared_stable_ticks":int((known&equal).sum()),"replay_event_and_key_tape_equal":bool(np.array_equal(s0,s1)),"camera_frames":ct,"gray_exact":int(g.sum()),"rgb_exact":int(cr.sum())}
        dup["physical_duplicate_admitted"]=bool(dup["same_endpoint_tick_and_event"] and known.all() and equal.all() and dup["replay_event_and_key_tape_equal"])
        allowed=all(c["native_admission"] for c in cert.values()) and dup["physical_duplicate_admitted"] and len(cert)==21
        pairs={str(k):[cert[f's{i}-d{k}']["h160_first_contact_offset"] for i in (0,1)] for k in range(9)}
        report={"credit_id":reg["seed"],"host":reg["host"],"role":"TRAIN","registered_anchor_tick":start,"case_sha256":digest(raw.read_bytes()),"registration_sha256":regsha,"anchor_rgb_sha256":digest(rgb),"anchor_phase":ini["phase_pair"],"source_prefix_wall_seconds":since,"source_natural_prefix_actions":len(pchoices),"actual_start_to_anchor_ticks_per_second":(start-4)/since,"duplicate":dup,"all_physical_controls_qualified":allowed,"branch_receipts":cert,"direction_contact_offsets_stream0_stream1":pairs,"free_contact_offsets":[cert['s0-free']['h160_first_contact_offset'],cert['s1-free']['h160_first_contact_offset']],"null_contact":"no observed physical contact by full H160 only if branch admitted","status":"Full source admission excludes partial clocks and differing fixed control physical states. Rendering audited separately. Strength/disagreement gates for gradient remain in the cross-host learner."}
    (d/"case-directions.json").write_text(json.dumps(report,indent=2)+"\n");print(reg["seed"],allowed,dup,pairs,flush=True)
if __name__=="__main__":run(Path(sys.argv[1]))
