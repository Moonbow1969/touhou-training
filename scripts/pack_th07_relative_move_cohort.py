"""Pack independently verified original TH07 route anchors into the H160 learner ABI."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import tarfile

import numpy as np
import torch

from scripts.fit_th07_focus_only import write
from scripts.fit_th07_relative_move_advantage import SCHEMA
from scripts.th07_adaptive_route_admission import (
    ADAPTIVE_PLAN_SHA, ENDEAVOR_ORDER_SHA, ENDEAVOR_SCHEDULING_SHA, OUTCOME_AMENDMENT_SHA,
    add_adaptive_roster, proved_inherited_words, verify_candidate_prefix,
    window_binding,
)
from scripts.th07_endeavor_outcome_admission import prospective_pair, receipt_custody, sensitivity_evidence
from scripts.th07_relative_move_advantage import DIRECTIONS, FORCED_TICKS, SURVIVAL_HORIZON
from scripts.th07_retail_fragment_intake import FRAME, PARENT, require, sha


PLAN_SHA="4ff72f6a9ab5b1f7ae6d2dd2ebdb066a751d6fdb8371b26ba30a71c316e0e1fc"
REPLENISHMENT_SHA="27e8fb25237824d56fb360d44fbd743cc7ae28f1f5abe0cfb1c8c9656cb65a1f"
CLOCK_AMENDMENT_SHA="d10e09f8ea535768d11b7fc147fe8296852c1e04b9118abff4cb38bff28a6f99"
CAMERA_BYTES=10752
COLOR_START=13824
COLOR_END=46080
WIRE_BYTES=46272
MISSING=np.iinfo(np.int16).min


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def member(archive,name):
    item=archive.getmember(name)
    require(item.isfile(),f"Non-regular native archive member {name}")
    with archive.extractfile(item) as stream:
        return stream.read()


def observed_phase(native):
    if native["boss_present"]==0 and native["active"]==0:
        return "stage1_route"
    if native["active"] and native["spell_index"]>0:
        return f"stage1_spell_{native['spell_index']}"
    if native["boss_present"] and native["boss_sub"]>=0:
        return f"stage1_boss_sub_{native['boss_sub']}"
    return "unknown"


def anchor(archive,registration,central,witness,rgb,actor,host_forward):
    raw_registration=member(archive,"registration.json")
    require(digest(raw_registration)==central["registration_sha256"] and json.loads(raw_registration)==registration,
            "Archived original runtime enrollment differs")
    main=json.loads(member(archive,"pivot.json"))
    pre=[json.loads(line) for line in member(archive,"prefix/decisions.ndjson").splitlines()]
    t=main["tick"]
    require(pre[-1]==main and pre[-2]["tick"]==t-4 and len(pre)==witness["physical_prefix_observed"],"Prefix anchor or observed predecessor differs")
    cameras=member(archive,"prefix/cameras.bin")
    require(len(cameras)==len(pre)*WIRE_BYTES,"Original pre-anchor camera tape size differs")
    now,older=cameras[-WIRE_BYTES:],cameras[-2*WIRE_BYTES:-WIRE_BYTES]
    previous=member(archive,"prior-gray.bin")
    require(older[:CAMERA_BYTES]==previous and len(previous)==CAMERA_BYTES
            and digest(older[:COLOR_START])==pre[-2]["camera_sha256"] and digest(now[:COLOR_START])==main["camera_sha256"]
            and rgb==now[COLOR_START:COLOR_END]==member(archive,"anchor-rgb.bin")
            and digest(rgb)==main["rgb_sha256"]==central["anchor_rgb_sha256"]==witness["anchor_rgb_sha256"]
            and main["phase_pair"]==central["anchor_phase"],"Original anchor photo and prior causal bytes disagree")
    native=main["phase_pair"][1]
    require((native["tick"],native["stageclock"])==(t,t) and native["state"]==0 and native["bomb_active"]==native["border"]==0,
            "Independent actor-ready opening rejected the photographed anchor")
    xy=np.asarray([struct.unpack("<f",struct.pack("<I",native[k]&0xffffffff))[0] for k in ("x_bits","y_bits")],dtype=np.float32)
    current=torch.from_numpy(np.frombuffer(now[:CAMERA_BYTES],np.uint8).copy().reshape(FRAME)).float()/255
    preceding=torch.from_numpy(np.frombuffer(previous,np.uint8).copy().reshape(FRAME)).float()/255
    assembled=torch.stack((current,(current-preceding).abs()))[None]
    with torch.inference_mode():
        heads=actor(assembled)
    replay=json.loads(member(archive,"policy-reforward.json"))
    sampler_checks=[]
    actual_first=[]
    for stream in range(2):
        group=(f"s{stream}-free",*(f"s{stream}-d{i}" for i in range(DIRECTIONS)))
        sampler=torch.Generator().manual_seed(registration["streams"][stream])
        local_state=sampler.get_state().numpy().tobytes()
        local_draw=[int(torch.multinomial(h.softmax(1),1,generator=sampler)) for h in heads[:4]]
        native_state=member(archive,f"{group[0]}/initial-rng.bin")
        native_draw=None
        for lane in group:
            first=json.loads(member(archive,f"{lane}/decisions.ndjson").splitlines()[0])
            if native_draw is None:
                native_draw=first["sampled"]
                actual_first.append({k:first[k] for k in ("tick","word","sampled")})
            check=replay[lane]
            require(first["tick"]==t and first["camera_sha256"]==main["camera_sha256"] and first["rgb_sha256"]==main["rgb_sha256"]
                    and first["sampling_seed"]==registration["streams"][stream] and first["sampled"]==native_draw
                    and member(archive,f"{lane}/initial-rng.bin")==native_state
                    and check["sampled_four_heads_reproduced"]==check["issued_native_words_reproduced"]==check["decisions"]>0,
                    "The original host did not attest exact shared-RNG draw and command conditioning")
        sampler_checks.append(dict(stream=stream,host_draw=native_draw,local_draw=local_draw,host_rng_sha256=digest(native_state),
                                   same_initial_state=local_state==native_state,local_multinomial_matches_host=local_draw==native_draw))
    current_sha=digest(now[:CAMERA_BYTES])
    prior_sha=digest(previous)
    observed_draws=[v["sampled"] for v in actual_first]
    if "source_sha256" in host_forward:
        raw_hashes={"current.bin":current_sha,"prior.bin":prior_sha}
        for item in sampler_checks:
            stream=item["stream"]
            raw_hashes[f"rng{stream}.bin"]=item["host_rng_sha256"]
            raw_hashes[f"observed{stream}.bin"]=current_sha
        require(host_forward["source_sha256"]==raw_hashes and host_forward["original_recorded_draws"]==observed_draws
                and host_forward.get("host",registration["host"]).lower()==registration["host"].lower(),
                "Native-runtime v2 source bytes, sampler or host identity differs")
        claimed=np.asarray(host_forward["original_move_logits"],dtype=np.float32)
    else:
        require(host_forward["current_sha256"]==current_sha and host_forward["prior_sha256"]==prior_sha
                and host_forward["record_first_rows"]==actual_first,"Original runtime v1 input or branch source changed")
        claimed=np.asarray(host_forward["move_logits"],dtype=np.float32)
    local=heads[0][0].numpy()
    require(host_forward["credit_id"]==registration["seed"] and host_forward["anchor_tick"]==t and host_forward["actor_sha256"]==PARENT
            and host_forward["archive_sha256"]==central["case_sha256"] and host_forward["four_draws_by_stream"]==observed_draws
            and claimed.shape==(DIRECTIONS,) and np.allclose(claimed,local,rtol=0,atol=1e-4),"Original-runtime logit authority mismatched signed archive or local calculation")
    return xy,claimed,observed_phase(native),dict(prior_gray_sha256=digest(previous),anchor_gray_hud_sha256=main["camera_sha256"],
                anchor_rgb_sha256=main["rgb_sha256"],anchor_previous_tick=t-4,host_first_draws_verified=20,host_torch=host_forward["torch"],
                host_python=host_forward.get("python"),locally_recomputed_logit_torch_version=str(torch.__version__),
                largest_local_logit_residual=float(np.max(np.abs(claimed-local))),rng_replay_checks=sampler_checks)


def endpoints(registration,central,witness,t):
    s=registration["streams"]
    life=np.full((DIRECTIONS+1,2),MISSING,np.int16)
    contact=np.full_like(life,MISSING)
    valid=np.zeros_like(life,dtype=bool)
    required={f"s{j}-{k}" for j in (0,1) for k in ("free",*(f"d{i}" for i in range(DIRECTIONS)))}|{"s0-fixed-tape"}
    require(set(registration["branch_order"])==set(registration["branches"])==set(central["branch_receipts"])==set(witness["branches"])==required,
            "Different enrolled, produced or independently checked physical branches")
    for arm in range(DIRECTIONS+1):
        for j in range(2):
            name=f"s{j}-free" if arm==0 else f"s{j}-d{arm-1}"
            spec=registration["branches"][name]
            actual=central["branch_receipts"][name]
            checked=witness["branches"][name]
            require(spec["sampling_seed"]==actual["sampling_seed"]==s[j] and spec["stream"]==j
                    and spec["direction"]==(None if arm==0 else arm-1) and actual["first_contact_tick"]==checked["first_contact_tick"],
                    "Shared physical stream, intervened direction or contact witnesses disagree")
            offset=actual["h160_first_contact_offset"]
            verified=actual["native_admission"] and checked["eligible_for_direction_comparison"]
            if offset is not None:
                require(type(offset) is int and 0<=offset<=32767 and checked["first_contact_tick"]==t+offset,"Native contact lead altered")
                life[arm,j]=contact[arm,j]=offset
            elif checked["horizon_censored"] and checked["observed_end_tick"]-t==SURVIVAL_HORIZON:
                life[arm,j]=SURVIVAL_HORIZON
                contact[arm,j]=-1
            if verified:
                require(int(life[arm,j])==checked["contact_or_right_censor_ticks"] and checked["all_original_words_consumed"]
                        and actual["no_actual_bomb_word"] and actual["anchor_rephotographed_exact"]
                        and checked["anchor_rgb_sha256"]==central["anchor_rgb_sha256"],"Admitted branch lacks exact native endpoint or conditioning")
                valid[arm,j]=True
    return life,contact,valid


def enrolled_match(plan, registration):
    enrolled = next((row for row in plan["anchors"] if row["credit_id"] == registration["seed"]), None)
    require(enrolled is not None, "Original credit outside the frozen roster")
    require(all(registration.get(key) == enrolled.get(key) for key in ("supplemental_plan_sha256",
                "clock_amendment_sha256", "adaptive_scientific_plan_sha256",
                "outcome_amendment_sha256", "order_amendment_sha256")),
            "Original replenishment or clock amendment is not bound to this source")
    return enrolled


def intake(path,plan,actor,allow_outcome_sensitivity=False):
    names=("registration.json","raw-closure.json","case-directions.json","physical-native-check.json")
    files={name:path/name for name in names}
    reg,closure,central,independent=[load(files[k]) for k in names]
    n=reg["credit_id"]
    arch=path/"native-full-route.tgz"
    archival_digest=sha(arch)
    reg_digest=sha(files["registration.json"])
    endeavor=reg.get("outcome_amendment_sha256")==OUTCOME_AMENDMENT_SHA
    closure_plan=ADAPTIVE_PLAN_SHA if endeavor else PLAN_SHA
    require(reg["role"]==independent["role"]=="train" and closure["role"]==central["role"]=="TRAIN"
            and path.name==str(n) and reg["seed"]==central["credit_id"]==independent["seed"]==closure["credit_id"]==n
            and archival_digest==closure["archive_sha256"]==central["case_sha256"] and closure["archive_bytes"]==arch.stat().st_size
            and reg_digest==central["registration_sha256"]==independent["registration_sha256"]==closure["registration_sha256"]
            and reg["parent_plan_sha256"]==PLAN_SHA and closure["central_sha256"]==closure_plan and reg["pure_visual_parent_sha256"]==PARENT,
            "Independent source registration, branch authority or original archive differs")
    match=enrolled_match(plan,reg)
    adaptive="anchor_window" in match
    t=independent["anchor_tick"]
    if adaptive:
        band=window_binding(reg,match,reg_digest)
        require(independent["prospective_band"]==list(band) and band[0]<=t<=band[1],
                "Selected literal anchor does not match the independent adaptive window")
    else:
        require(t==reg["tick"]==match["tick"],"Fixed enrollment clock changed")
    if endeavor:
        require(central["registered_anchor_tick"]==band[0] and central["actual_registered_anchor_tick"]==t,
                "Endeavor nominal clock and literal native clock were interchanged")
    require(reg["host"].lower()==central["host"].lower()==match["host"].lower()
            and t==(central["actual_registered_anchor_tick"] if endeavor else central["registered_anchor_tick"])
            and central.get("anchor_tick",t)==t
            and reg["streams"]==[2*n,2*n+1] and reg["intervention_ticks"]==FORCED_TICKS
            and reg["horizon_ticks"]==SURVIVAL_HORIZON and independent["complete_anchor"],"Original did not reach a registered exact anchor")
    rgb=(path/"anchor-rgb96.bin").read_bytes()
    require(len(rgb)==3*np.prod(FRAME),"Wrong independently preserved low-color camera byte shape")
    logit_path=path/"root-policy-reforward-v2.json"
    if not logit_path.is_file():
        logit_path=path/"root-policy-reforward.json"
    require(logit_path.is_file(),"Original runtime movement-logit proof has not sealed")
    with tarfile.open(arch) as raw:
        xy,logits,phase,proof=anchor(raw,reg,central,independent,rgb,actor,load(logit_path))
        if adaptive:
            pivot=json.loads(member(raw,"pivot.json"))
            prefix,selector=verify_candidate_prefix(raw,band,pivot)
            require(pivot["tick"]==t and selector["candidate_count"]==independent["checked_candidate_count"]
                    and independent["exact_native_gate"],"Physical adaptive verifier and signed selector replay disagree")
            inherited={arm:proved_inherited_words(raw,prefix,pivot,arm) for arm in ("s0-free","s0-fixed-tape")}
            require(len(set(inherited.values()))==1,"Retained physical prefix differs between root and fixed duplicate")
            proof.update(**selector,inherited_native_input_prefix_sha256=inherited,
                         adaptive_scientific_plan_sha256=ADAPTIVE_PLAN_SHA)
            if endeavor:
                receipt_custody(path,raw,reg,independent,central,archival_digest)
                outcome=sensitivity_evidence(raw,independent,central,t)
                require(outcome["state_complete"] or allow_outcome_sensitivity,
                        "Endeavor incomplete state needs a separate explicit outcome-only sensitivity pack")
                proof.update(outcome,outcome_amendment_sha256=OUTCOME_AMENDMENT_SHA)
                if "order_amendment_sha256" in reg:
                    proof.update(prospective_pair(raw,reg,independent),order_amendment_sha256=reg["order_amendment_sha256"])
    life,contact,valid=endpoints(reg,central,independent,t)
    qualified=bool(central["all_physical_controls_qualified"] and independent["qualified"] and central["duplicate"]["physical_duplicate_admitted"])
    arr=dict(rgb=np.frombuffer(rgb,np.uint8).reshape(3,*FRAME),root_move_logits=logits,credit_id=np.int64(n),anchor_tick=np.int64(t),
             native_arrival_xy=xy,survival_ticks=life,first_contact_lead=contact,valid=valid)
    row=dict(credit_id=n,anchor_tick=t,phase=phase,original_receipt_sha256=sha(files["physical-native-check.json"]),qualified=qualified,
             case_receipt_sha256=sha(files["case-directions.json"]),native_archive_sha256=archival_digest,registration_sha256=reg_digest,
             root_runtime_forward_sha256=sha(logit_path),streams=reg["streams"],**proof)
    return arr,row


def skipped_source(path,plan):
    reg,disposition=[load(path/name) for name in ("registration.json","disposition.json")]
    n=reg["seed"]
    match=enrolled_match(plan,reg)
    adaptive="anchor_window" in match
    require(reg["parent_plan_sha256"]==PLAN_SHA and reg["pure_visual_parent_sha256"]==PARENT
            and reg["role"]=="train" and disposition["role"]=="TRAIN" and disposition["credit_id"]==n
            and (adaptive or reg["tick"]==match["tick"]) and reg["host"].lower()==match["host"].lower()
            and disposition["anchored"] is False and disposition["eligible"] is False and disposition["no_replacement"] is True,
            "Unanchored original not bound to the unchanged recorded prospective slot")
    evidence=path/"no-anchor-source.tgz"
    require(sha(evidence)==disposition["archive_sha256"],"Physical no-anchor archive changed")
    timing={}
    if adaptive:
        band=window_binding(reg,match,sha(path/"registration.json"))
        with tarfile.open(evidence) as raw:
            prefix,timing=verify_candidate_prefix(raw,band,None)
        require(prefix[-1]==disposition["last_observation"],"Adaptive no-anchor endpoint disagrees with the original prefix")
    return dict(credit_id=n,anchor_tick=None if adaptive else reg["tick"],host=reg["host"],original_disposition=disposition["source_disposition"],
                gameover=disposition["gameover"],last_observation=disposition["last_observation"],
                registration_sha256=sha(path/"registration.json"),physical_source_sha256=disposition["archive_sha256"],
                disposition_sha256=sha(path/"disposition.json"),policy_label_rows=0,**timing)


def excluded_source(path,plan):
    registration_path=path/"registration.json"
    reg=load(registration_path)
    if reg.get("adaptive_scientific_plan_sha256"):
        return excluded_adaptive(path,plan,reg)
    names=("physical-source.json","case-directions.json","independent-native-check.json")
    files=[path/name for name in names]
    transfer,central,checked=[load(p) for p in files]
    arch=path/"native-full-route.tgz"
    n=reg["seed"]
    match=enrolled_match(plan,reg)
    require(match is not None and reg["parent_plan_sha256"]==PLAN_SHA and reg["pure_visual_parent_sha256"]==PARENT
            and reg["role"]==checked["role"]=="train" and central["role"]=="TRAIN"
            and reg["tick"]==match["tick"]==central["registered_anchor_tick"] and reg["host"].lower()==match["host"].lower()
            and sha(registration_path)==central["registration_sha256"]==checked["registration_sha256"]
            and n==transfer["seed"]==central["credit_id"]==checked["seed"] and not checked["qualified"]
            and not central["all_physical_controls_qualified"] and sha(arch)==transfer["archive_sha256"]==central["case_sha256"]
            and arch.stat().st_size==transfer["size"] and sha(files[2])==central["independent_native_sha256"],
            "Host-specific technical exclusion is not backed by original and independent custody")
    return dict(credit_id=n,anchor_tick=reg["tick"],host=reg["host"],original_disposition=central["source_physical_disposition"],
                registered_anchor_observed=central["registered_anchor_observed"],physical_source_sha256=transfer["archive_sha256"],
                central_receipt_sha256=sha(files[1]),independent_receipt_sha256=sha(files[2]),
                physical_prefix_observed=checked["physical_prefix_observed"],branch_receipts=central["branch_receipts"],
                independent_branches=checked["branches"],technical_issues=central["technical_issues"],policy_label_rows=0)


def excluded_adaptive(path,plan,reg):
    n=reg["seed"]
    match=enrolled_match(plan,reg)
    reg_sha=sha(path/"registration.json")
    band=window_binding(reg,match,reg_sha)
    receipt=path/"physical-native-check.json"
    checked=load(receipt)
    closure=load(path/"raw-closure.json")
    archive=path/"native-full-route.tgz"
    archive_sha=sha(archive)
    endeavor=reg.get("outcome_amendment_sha256")==OUTCOME_AMENDMENT_SHA
    expected_lineage=ADAPTIVE_PLAN_SHA if endeavor else PLAN_SHA
    require(path.name==str(n) and reg["role"]==checked["role"]=="train" and closure["role"]=="TRAIN"
            and reg["parent_plan_sha256"]==PLAN_SHA and closure["central_sha256"]==expected_lineage and reg["pure_visual_parent_sha256"]==PARENT
            and n==checked["seed"]==closure["credit_id"] and reg_sha==closure["registration_sha256"]==checked["registration_sha256"]
            and archive_sha==closure["archive_sha256"] and archive.stat().st_size==closure["archive_bytes"]
            and (not checked["qualified"] or (endeavor and not checked["state_complete"])),
            "Unqualified adaptive source does not bind original or independent evidence")
    with tarfile.open(archive) as raw:
        require(digest(member(raw,"registration.json"))==reg_sha,"Adaptive native archive enrollment differs")
        pivot=json.loads(member(raw,"pivot.json")) if checked["complete_anchor"] else None
        prefix,timing=verify_candidate_prefix(raw,band,pivot)
        if endeavor:
            central=load(path/"case-directions.json")
            receipt_custody(path,raw,reg,checked,central,archive_sha)
            if checked["outcome_exact"]:
                timing.update(sensitivity_evidence(raw,checked,central,pivot["tick"]))
            else:
                timing.update(outcome_exact=False,state_complete=False,state_evidence="unqualified")
            if "order_amendment_sha256" in reg:
                timing.update(prospective_pair(raw,reg,checked),order_amendment_sha256=reg["order_amendment_sha256"])
    t=checked.get("anchor_tick")
    require(t==(pivot["tick"] if pivot is not None else None) and len(prefix)==checked["physical_prefix_observed"]
            and timing["candidate_count"]==checked.get("checked_candidate_count",0)
            and (checked.get("prospective_band")==list(band) or (endeavor and not checked["complete_anchor"] and "prefix" in checked["issues"])),
            "Adaptive exclusion timing/receipt disagrees")
    return dict(credit_id=n,anchor_tick=t,host=reg["host"],original_disposition="incomplete native adaptive branches",
                registered_anchor_observed=checked["complete_anchor"],physical_source_sha256=archive_sha,
                independent_receipt_sha256=sha(receipt),physical_prefix_observed=len(prefix),
                independent_branches=checked["branches"],technical_issues=checked["issues"],policy_label_rows=0,**timing)


def run(args):
    require(sha(args.plan)==PLAN_SHA and sha(args.parent)==PARENT,"Frozen cohort or root actor changed")
    roster=load(args.plan)
    require(bool(args.replenishment_plan)==bool(args.clock_amendment), "Use both registered replenishment documents")
    if args.replenishment_plan:
        require(sha(args.replenishment_plan)==REPLENISHMENT_SHA and sha(args.clock_amendment)==CLOCK_AMENDMENT_SHA,
                "Replenishment source or its prospective clock amendment changed")
        extra, amend = load(args.replenishment_plan), load(args.clock_amendment)
        require(extra["initial_plan_sha256"]==PLAN_SHA and amend["replenishment_plan_sha256"]==REPLENISHMENT_SHA,
                "Replenishment documents do not bind the initial original roster")
        changed = set(amend["replace_only_unopened_credits"])
        for prior in extra["anchors"]:
            new = dict(prior, host=extra["host"], supplemental_plan_sha256=REPLENISHMENT_SHA)
            if prior["credit_id"] in changed:
                require(prior["tick"]==amend["old_clock"], "Prospective amended clock differs")
                new.update(tick=amend["new_clock"], clock_amendment_sha256=CLOCK_AMENDMENT_SHA)
            roster["anchors"].append(new)
    adaptive_path=getattr(args,"adaptive_plan",None)
    endeavor_amendment=getattr(args,"endeavor_outcome_amendment",None)
    endeavor_order=getattr(args,"endeavor_order_amendment",None)
    endeavor_scheduling=getattr(args,"endeavor_scheduling_amendment",None)
    sensitivity=getattr(args,"endeavor_outcome_sensitivity",False)
    require(not endeavor_amendment or adaptive_path,"Endeavor needs the signed adaptive plan and amendment")
    require(not (endeavor_order or endeavor_scheduling) or endeavor_amendment,
            "Endeavor order or scheduling amendment needs the signed outcome amendment")
    require(not sensitivity or endeavor_amendment,"Outcome sensitivity requires the Endeavor amendment")
    if adaptive_path:
        add_adaptive_roster(roster,adaptive_path,PLAN_SHA,endeavor_amendment,endeavor_order,endeavor_scheduling)
    torch.set_num_threads(1)
    actor=torch.jit.load(str(args.parent),map_location="cpu").eval()
    paths=sorted(args.case,key=lambda p:int(p.name))
    every=paths+args.void_case+args.excluded_case
    require(len(every)==len({p.name for p in every}),"Duplicate original restored credit")
    packed,receipts=zip(*(intake(path,roster,actor,sensitivity) for path in paths),strict=True)
    void=[skipped_source(p,roster) for p in sorted(args.void_case,key=lambda p:int(p.name))]
    excluded=[excluded_source(p,roster) for p in sorted(args.excluded_case,key=lambda p:int(p.name))]
    args.output.mkdir()
    npz=args.output/"native-anchors.npz"
    np.savez_compressed(npz,**{k:np.stack([a[k] for a in packed]) for k in packed[0]})
    binding=dict(schema=SCHEMA,role="train",npz_sha256=sha(npz),parent_sha256=PARENT,cohort_plan_sha256=PLAN_SHA,
                 forced_native_ticks=FORCED_TICKS,horizon_native_ticks=SURVIVAL_HORIZON,rng_streams=2,no_bomb_training_only=True,
                 arm_order=["baseline",*range(DIRECTIONS)],anchors=list(receipts),unanchored_physical_sources=void,
                 excluded_physical_sources=excluded,packer_sha256=sha(Path(__file__)))
    if args.replenishment_plan:
        binding.update(supplemental_plan_sha256=REPLENISHMENT_SHA, clock_amendment_sha256=CLOCK_AMENDMENT_SHA)
    if adaptive_path:
        adaptive_count=sum("anchor_window" in item for item in receipts)
        binding.update(adaptive_scientific_plan_sha256=ADAPTIVE_PLAN_SHA,
                       source_timing_counts={"fixed":len(receipts)-adaptive_count,"adaptive":adaptive_count})
    if endeavor_amendment:
        binding.update(outcome_amendment_sha256=OUTCOME_AMENDMENT_SHA,
                       endeavor_outcome_mode="outcome-only-sensitivity" if sensitivity else "strict-state",
                       complete_state_adaptive_endeavor=sum(item.get("state_evidence")=="strict" for item in receipts),
                       outcome_only_adaptive_endeavor=sum(item.get("state_evidence")=="outcome-only-sensitivity" for item in receipts))
    if endeavor_order:
        binding["endeavor_order_amendment_sha256"]=ENDEAVOR_ORDER_SHA
    if endeavor_scheduling:
        binding["endeavor_scheduling_amendment_sha256"]=ENDEAVOR_SCHEDULING_SHA
    write(args.output/"admission.json",binding)
    print(json.dumps(dict(npz_sha256=binding["npz_sha256"],admission_sha256=sha(args.output/"admission.json"),anchors=list(receipts))),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","parent","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--case",type=Path,required=True,action="append")
    cli.add_argument("--void-case",type=Path,action="append",default=[])
    cli.add_argument("--excluded-case",type=Path,action="append",default=[])
    cli.add_argument("--replenishment-plan",type=Path)
    cli.add_argument("--clock-amendment",type=Path)
    cli.add_argument("--adaptive-plan",type=Path)
    cli.add_argument("--endeavor-outcome-amendment",type=Path)
    cli.add_argument("--endeavor-order-amendment",type=Path)
    cli.add_argument("--endeavor-scheduling-amendment",type=Path)
    cli.add_argument("--endeavor-outcome-sensitivity",action="store_true")
    run(cli.parse_args())
