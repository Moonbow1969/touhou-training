"""Learn an open-loop current-contact detector from authenticated native TH07 cameras."""

import argparse
from collections import Counter
import hashlib
import json
from itertools import combinations
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_focus_only import write
from scripts.fit_th07_stage1_movement_head import encode
from scripts.score_th07_ordinary_contact_training import events, qualified_ticks
from scripts.th07_retail_fragment_intake import (
    FRAME, PARENT, camera_rows, forward, require, sha, slot_words, table,
)


ORIGINAL = (("5dfa48899491d612fc2f46a6f5928b04ef92baeaffd85c65c40930b121b81ffb",
             "c7f5f24a8a09a552db426f20e5d2effc57a6a2d580ee8e7eddfaae567b4db618"),
            ("82331bea0673bc26004b5c9deb4afa298cf3738716080941869162d9194e64c4",
             "722be4ea2ce4cb65157e5e03f3c82d4d5a08eb89f6ca03c4312994faeb98b8c7"))
TRANSFER_PROTOCOL = "77eebf40602438fdffe6fd7238d82af680382a65e7621f920fd8c298dd0de18d"
TRANSFER_SUMMARY = "c3623c6771d1f5b501a48f4af8ebb2b17231c9c13c7f71cf28191bbfd7321302"
TRAIN_SEEDS = tuple(range(21770621,21770627))
TRANSFER_SEEDS = (21770631,21770632)
ARMS = ("frozen_features","local_temporal_conv")
FALSE_LIMIT = .004
DEADLINES = (8,11)
UPDATES = 100
PER_CLASS_SOURCE = 8
SEED = 21770921


def load(path):
    return json.loads(path.read_bytes())


def known_contact(tick, clock, active):
    sample = clock.get(tick)
    if sample is None:
        return -1, -1, "unobserved_native_row"
    if sample["state"] not in (0,1,2,3):
        return -1, -1, "unrecognized_native_state"
    if sample["state"] != 2 or sample["respawn_countdown"] == 0 or sample["bomb_active"]:
        reason = "post_commit_visible_lock" if sample["state"] == 2 and not sample["respawn_countdown"] else "known_negative"
        return 0, -1, reason
    contact = active.get(tick)
    if contact is None:
        return -1, -1, "missing_unique_contact_onset_or_contiguous_lock"
    return 1, contact, "known_active_lock"


def active_ticks(clock, contacts):
    active = {}
    for event in contacts:
        begin = event["contact_tick"]
        initial = clock[begin]
        now = begin
        while now in clock:
            sample = clock[now]
            if (sample["state"] != 2 or sample["respawn_countdown"] <= 0 or sample["bomb_active"]
                    or sample["misses"] != initial["misses"] or sample["bombs"] != initial["bombs"]):
                break
            require(now not in active, "A native decision overlaps two exact original contacts")
            active[now] = begin
            now += 1
    return active


def physical(study, lane, scope, seal, actor, joined=None):
    seed = lane["seed"]
    folder = study/"raw"/f"{seed}-parent"
    transfer_path = folder/"source-transfer.json"
    transfer = load(transfer_path)
    proof = load(folder/"verified.json")
    disposition = load(folder/"disposition.json")
    require(transfer["protocol_sha256"] == scope and all(transfer[k] == lane[k] for k in ("seed","host","arm"))
            and sha(transfer_path)==seal["source_transfer_sha256"] and seal["contact_input_qualified"]
            and all(proof[k]==lane[k] for k in ("seed","role","sha256","arm","native_rank"))
            and proof["passed"] and lane["role"]=="train" and lane["sha256"]==PARENT
            and lane["native_rank"]==1 and disposition["status"]=="verified",
            "Original Normal TRAIN camera, actor or source receipt differs")
    if joined is not None:
        receipts = study/"scores"/str(seed)
        camera_receipt = receipts/"actor-ack-result.json"
        require(joined["sha_contact_receipt"]==sha(receipts/"contact.json")
                and joined["sha_actual_camera"]==sha(camera_receipt)
                and load(camera_receipt)["action_input"]=="Original parent used only legacy input. External packet observation was strictly passive.",
                "Transfer legacy input or direct sidecar was not sealed")
    for name in ("verified.json","disposition.json","controls.csv","applied.csv","native-input.csv",
                 "policy-trace.npz","record-stage1.bin"):
        require(sha(folder/name)==transfer["member_sha256"][name], "Exact original artifact changed")
    side = folder/"contact-observer"
    bound = load(side/"sidecar-transfer.json")
    require(bound==seal["sidecar"]==disposition["contact_sidecar_sha256"] and
            load(side/"contact-sensor-exit.json")["observer_exit"]==0, "Missing original passive sensor custody")
    for name,digest in bound.items():
        require(sha(side/name)==digest, "Direct contact witness bytes changed")
    raw = (folder/"record-stage1.bin").read_bytes()
    require(len(raw)>=48 and (len(raw)-44)%4==0,"Original native replay words are truncated")
    slot = list(struct.iter_unpack("<HH",raw[44:]))
    clock, conflicts, _ = qualified_ticks(side/"original-contact.csv",slot)
    onsets = events(clock)
    require(onsets==seal["direct_contact_events"] and conflicts==seal["discarded_conflict_ticks"]
            and len(clock)==seal["exact_direct_native_ticks"], "Direct contact qualification did not reproduce")
    active = active_ticks(clock,onsets)
    native,controls,applied = (table(folder/name) for name in ("native-input.csv","controls.csv","applied.csv"))
    live, words = slot_words(folder,native,"game_start")
    require(np.all(live["shot"]==0) and np.all(live["rank"]==1) and not np.any(live["continues"]),
            "The original recording changed Reimu A, difficulty or native course")
    with np.load(folder/"policy-trace.npz",allow_pickle=False) as data:
        trace = {k:data[k] for k in ("frames","native_tick","camera_ns","action","logp","value")}
    decisions = camera_rows(native,controls,applied,trace)
    frames,ticks = trace["frames"],trace["native_tick"]
    require(frames.dtype==np.uint8 and frames.shape==(len(ticks),*FRAME), "Wrong legacy camera dimensions")
    original_earlier = np.concatenate((frames[:1],frames[:-1]))
    re_lp,re_value = forward(actor,frames,original_earlier,trace["action"].astype(np.int64))
    logp_error = float(np.max(abs(re_lp-trace["logp"])))
    value_error = float(np.max(abs(re_value-trace["value"])))
    require(logp_error<=8e-4 and value_error<=3e-4, "Legacy pixels do not reproduce the actual frozen actor behavior")
    before = np.searchsorted(native["ns"],trace["camera_ns"],side="right")-1
    require(np.all(before>=0), "Original camera lacks an earlier native clock")
    simultaneous = (native["stage"][before]==1)&(native["tick"][before]==ticks)&(decisions["stage"]==1)
    causal = np.r_[False,np.diff(ticks)==4]&simultaneous&np.r_[False,simultaneous[:-1]]
    pick = np.flatnonzero(causal)
    now = frames[pick]
    earlier = frames[pick-1]
    timestamps = ticks[pick].astype(np.int64)
    labels = []
    for tick in timestamps:
        if tick not in words[1] or tick-1 not in words[1]:
            labels.append((-1,-1,"missing_consumed_native_words"))
            continue
        require((words[1][tick],words[1][tick-1])==(slot[tick][0]&247,slot[tick-1][0]&247), "Conflicting original current/previous consumed input")
        labels.append(known_contact(int(tick),clock,active))
    delta = np.abs(now.astype(np.int16)-earlier.astype(np.int16)).astype(np.uint8)
    frozen, feature_parity = encode(actor,np.stack((now,delta),axis=1),"cpu")
    y = np.array([label for label,_,_ in labels],dtype=np.int8)
    event_tick = np.array([tick for _,tick,_ in labels],dtype=np.int64)
    require(len(y) and np.any(y==1) and np.any(y==0), "Original camera cannot bound both current contact classes")
    receipt = dict(seed=seed,host=lane["host"],role="train",source_transfer_sha256=sha(transfer_path),
                   legacy_gray_trace_sha256=sha(folder/"policy-trace.npz"),contact_sensor_sha256=bound["original-contact.csv"],
                   exact_native_ticks=len(clock),discarded_conflicts=conflicts,registered_original_decisions=len(ticks),
                   missing_exact_stage1_camera_pair=len(ticks)-len(pick),usable_past_only_camera_pairs=int(len(pick)),
                   decided_truth=int((y>=0).sum()),native_current_positive=int((y==1).sum()),
                   omitted_unknown_truth=int((y<0).sum()),truth_reason_counts=dict(Counter(k for _,_,k in labels)),
                   exact_contact_ticks=[r["contact_tick"] for r in onsets],legacy_max_logp_error=logp_error,
                   legacy_max_value_error=value_error,frozen_feature_parity=feature_parity)
    return dict(seed=seed, y=y, ticks=timestamps, event=event_tick, x=frozen,
                recovery=np.array([reason=="post_commit_visible_lock" for _,_,reason in labels]),
                pixels=torch.from_numpy(np.stack((earlier,now),axis=1)), proof=receipt)


def primary(study, expected, digest, actor):
    protocol = study/"protocol.json"
    summary = study/"direct-contact-summary.json"
    require(sha(protocol)==expected and sha(summary)==digest, "Native contact corpus changed")
    plan,seal = load(protocol),load(summary)
    require(plan["role"]==seal["role"]=="train" and plan["actor_sha256"]==seal["parent_sha256"]==PARENT
            and seal["protocol_sha256"]==expected, "The source is outside original TRAIN")
    by_seed = {r["seed"]:r for r in seal["originals"]}
    return [physical(study,row,expected,by_seed[row["seed"]],actor) for row in plan["lanes"]]


def external(study, actor):
    protocol = study/"protocol.json"
    summary = study/"joint-summary.json"
    require(sha(protocol)==TRANSFER_PROTOCOL and sha(summary)==TRANSFER_SUMMARY,
            "The independently sealed 631/632 source changed")
    plan,seal = load(protocol),load(summary)
    require(plan["role"]=="train" and plan["actor_sha256"]==PARENT and
            seal["registration_sha256"]==TRANSFER_PROTOCOL and tuple(sorted(r["seed"] for r in plan["lanes"]))==TRANSFER_SEEDS,
            "Wrong transfer originals")
    joined = {r["seed"]:r for r in seal["originals"]}
    return [physical(study,row,TRANSFER_PROTOCOL,load(study/"scores"/str(row["seed"])/"contact.json"),actor,joined[row["seed"]])
            for row in plan["lanes"]]


class LocalTemporalConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Conv3d(1,8,kernel_size=(2,5,5),stride=(1,2,2),padding=(0,2,2))
        self.spatial = nn.Sequential(nn.SiLU(),nn.Conv2d(8,12,3,stride=2,padding=1),nn.SiLU(),
                                     nn.Conv2d(12,16,3,stride=2,padding=1),nn.SiLU())
        self.final = nn.Linear(80,1)

    def forward(self, image):
        x = self.spatial(self.time(image[:,None]).squeeze(2))
        mean = F.adaptive_avg_pool2d(x,(2,2)).flatten(1)
        peak = x.amax((2,3))
        return self.final(torch.cat((mean,peak),1))[:,0]


def architectures(arm):
    return nn.Linear(128,1) if arm=="frozen_features" else LocalTemporalConv()


def train(rows, arm, device):
    digest = hashlib.sha256(",".join(str(r["seed"]) for r in rows).encode()).digest()
    seed = SEED+int.from_bytes(digest[:3],"little")
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    model = architectures(arm).to(device)
    key = "x" if arm=="frozen_features" else "pixels"
    means = torch.stack([r["x"][r["y"]>=0].mean(0) for r in rows]).mean(0).to(device)
    scale = (torch.stack([(r["x"][r["y"]>=0].to(device)-means).square().mean(0)
                           for r in rows]).mean(0)).sqrt().clamp_min(.05)
    draws = [[np.flatnonzero(row["y"]==y) for y in (0,1)] for row in rows]
    images = [r[key].to(device) for r in rows]
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.02)
    loss_log = []
    for step in range(1,UPDATES+1):
        sampled = [torch.cat([x[random.choice(group,PER_CLASS_SOURCE,replace=True)] for group in source])
                   for x,source in zip(images,draws,strict=True)]
        x = torch.cat(sampled)
        if arm=="frozen_features":
            logits = model((x-means)/scale)[:,0]
        else:
            logits = model(x.float()/255.)
        truth = torch.arange(2,device=device).float().repeat_interleave(PER_CLASS_SOURCE).repeat(len(rows))
        loss = F.binary_cross_entropy_with_logits(logits,truth)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (1,UPDATES) or step%25==0:
            require(torch.isfinite(loss),"Current contact fit became nonfinite")
            loss_log.append(dict(update=step,balanced_training_bce=float(loss.detach())))
    return dict(model=model.eval(),center=means,scale=scale,fit_history=loss_log,
                train_ids=[r["seed"] for r in rows],seed=seed)


def predict(model, row, arm, device):
    with torch.inference_mode():
        inputs = (row["x"] if arm=="frozen_features" else row["pixels"]).split(128)
        scores = []
        for batch in inputs:
            x = batch.to(device)
            if arm=="frozen_features":
                logits = model["model"]((x-model["center"])/model["scale"])[:,0]
            else:
                logits = model["model"](x.float()/255.)
            scores.append(logits.double().sigmoid().cpu().numpy())
        return np.concatenate(scores)


def calibrated(oof):
    neg = np.concatenate([p[row["y"]==0] for row,p in oof])
    eligible = sum(int((row["y"]>=0).sum()) for row,_ in oof)
    allowed = int(np.floor(FALSE_LIMIT*eligible))
    require(len(neg)>allowed,"Cannot establish low-rate false request thresholds")
    threshold = float(np.nextafter(np.sort(neg)[::-1][allowed],np.inf))
    false = int((neg>=threshold).sum())
    require(false/eligible<=FALSE_LIMIT,"Threshold exceeds dose from training-only calibration")
    return dict(threshold=threshold,calibration_false_requests=false,calibration_known_decisions=eligible,
                calibration_known_negatives=len(neg),maximum_target_false_probability=FALSE_LIMIT,
                calibration_original_ids=[row["seed"] for row,_ in oof])


def score(row, predicted, decision):
    y,ticks,active = row["y"],row["ticks"],row["event"]
    requested = predicted>=decision["threshold"]
    events_result = []
    for contact in row["proof"]["exact_contact_ticks"]:
        yes = np.flatnonzero(active==contact)
        eligible = [int(ticks[i]-contact) for i in yes]
        first = min([int(ticks[i]-contact) for i in yes if requested[i]],default=None)
        events_result.append(dict(original_contact_tick=contact,physical_active_cameras=len(yes),
                                  actual_capture_delays=eligible,first_reported_capture_delay=first,
                                  **{f"detected_by_{k}":bool(first is not None and first<=k) for k in DEADLINES},
                                  **{f"known_eligible_by_{k}":any(a<=k for a in eligible) for k in DEADLINES}))
    return dict(seed=row["seed"],calibration=decision,verified_decisions=int((y>=0).sum()),negative_decisions=int((y==0).sum()),
                positive_decisions=int((y==1).sum()),unknown_truth_decisions=int((y<0).sum()),
                false_requests=int(((y==0)&requested).sum()),true_requests=int(((y==1)&requested).sum()),
                unresolved_requests=int(((y<0)&requested).sum()),past_exact_cameras=len(y),events=events_result,
                out_of_response_interval_zero_countdown_false_requests=int(sum(bool(flag) and target==0 and lock
                    for target,flag,lock in zip(y,requested,row["recovery"],strict=True))))


def aggregate(rows):
    false = np.array([r["false_requests"] for r in rows])
    unknown_requests = np.array([r["unresolved_requests"] for r in rows])
    known = np.array([r["verified_decisions"] for r in rows])
    camera = np.array([r["past_exact_cameras"] for r in rows])
    chosen = np.random.default_rng(SEED).integers(0,len(rows),size=(20000,len(rows)))
    bootstrap = false[chosen].sum(1)/known[chosen].sum(1)
    upper = float(np.quantile(bootstrap,.95))
    events_result = [e for row in rows for e in row["events"]]
    return dict(original_credits=len(rows),physically_certified_contact_events=len(events_result),
                **{f"detected_by_{k}":sum(r[f"detected_by_{k}"] for r in events_result) for k in DEADLINES},
                **{f"known_eligible_by_{k}":sum(r[f"known_eligible_by_{k}"] for r in events_result) for k in DEADLINES},
                false_requests=int(false.sum()),verified_decisions=int(known.sum()),past_exact_cameras=int(camera.sum()),
                unknown_request_count=int(unknown_requests.sum()),
                false_probability_per_verified_decision=float(false.sum()/known.sum()),
                false_probability_per_verified_negative=float(false.sum()/sum(r["negative_decisions"] for r in rows)),
                false_probability_population_bracket=[float(false.sum()/camera.sum()),float((false+unknown_requests).sum()/camera.sum())],
                descriptive_credit_bootstrap_95_upper=upper,
                passes_observed_false_rate=bool(float(false.sum()/known.sum())<=FALSE_LIMIT),
                passes_descriptive_upper=bool(upper<=FALSE_LIMIT))


def fit_all(rows, transfer, arm, device):
    ids = tuple(r["seed"] for r in rows)
    receipts = []
    cache = {}
    for first,second in combinations(ids,2):
        held = (first,second)
        result = train([r for r in rows if r["seed"] not in held],arm,device)
        actual = [r for r in rows if r["seed"] in held]
        cache[held] = {r["seed"]:predict(result,r,arm,device) for r in actual}
        receipts.append(dict(excluded=list(held),train_ids=result["train_ids"],seed=result["seed"],history=result["fit_history"]))
        print(json.dumps(dict(arm=arm,purpose="inner calibration two-credit exclusion",excluded=held,
                              final_loss=result["fit_history"][-1]["balanced_training_bce"])),flush=True)
    primary_reports,oof = [],[]
    for held in rows:
        train_rows = [r for r in rows if r is not held]
        scores = [(r,cache[tuple(sorted((held["seed"],r["seed"])))][r["seed"]]) for r in train_rows]
        gate = calibrated(scores)
        require(held["seed"] not in gate["calibration_original_ids"],"Outer score entered its threshold")
        model = train(train_rows,arm,device)
        predicted = predict(model,held,arm,device)
        oof.append((held,predicted))
        result = score(held,predicted,gate)
        primary_reports.append(result)
        receipts.append(dict(excluded=[held["seed"]],train_ids=model["train_ids"],seed=model["seed"],history=model["fit_history"]))
        print(json.dumps(dict(arm=arm,source=held["seed"],false=result["false_requests"],
                              decisions=result["verified_decisions"],detections=[sum(e[f"detected_by_{k}"] for e in result["events"]) for k in DEADLINES])),flush=True)
    final = train(rows,arm,device)
    independent_gate = calibrated(oof)
    transfer_report = [score(r,predict(final,r,arm,device),independent_gate) for r in transfer]
    weights = dict(module=final["model"].state_dict(),center=final["center"],scale=final["scale"],
                   threshold=independent_gate["threshold"],architecture=arm)
    weights.update(module={k:v.cpu() for k,v in weights["module"].items()},center=weights["center"].cpu(),scale=weights["scale"].cpu())
    return dict(primary=primary_reports,primary_summary=aggregate(primary_reports),transfer=transfer_report,
                transfer_summary=aggregate(transfer_report) if transfer_report else None,
                final_gate_from_six_credit_out=independent_gate,optimization_history=receipts,final_fit=final["fit_history"]), weights


def run(args):
    require(sha(args.parent)==PARENT,"The authentic original parent changed")
    torch.set_num_threads(2)
    started = time.monotonic()
    device = torch.device(args.device)
    args.output.mkdir()
    actor = torch.jit.load(str(args.parent),map_location="cpu").eval()
    rows = [r for study,(scope,summary) in zip((args.pilot,args.expansion),ORIGINAL,strict=True)
            for r in primary(study,scope,summary,actor)]
    require(tuple(sorted(r["seed"] for r in rows))==TRAIN_SEEDS,"The six qualified primary credits differ")
    transfer = external(args.transfer,actor) if args.transfer else []
    for row in rows+transfer:
        require(row["seed"] in TRAIN_SEEDS+TRANSFER_SEEDS,"Unexpected G1 TRAIN source")
    protocol = dict(role="original TRAIN credits only",parent_sha256=PARENT,code_sha256=sha(Path(__file__)),
                    primary_seeds=list(TRAIN_SEEDS),transfer_seeds=[r["seed"] for r in transfer],
                    false_request_probability_limit=FALSE_LIMIT,event_detection_native_tick_deadlines=list(DEADLINES),
                    architectures=list(ARMS),updates_each_fit=UPDATES,decision_sampling="Per source eight known positives and eight known negatives, each update.",
                    clock="Actual legacy t and genuine t-4 camera, witnessed before/after by native original state. Legacy actor logp and value are reproduced.",
                    label="Active state 2 and positive original countdown after an exact witnessed 0 to 2 onset. Same state with elapsed response window is a negative.",
                    threshold="Nested credit-out calibration excludes each outside source entirely. Independent 631/632 use the all-six head with threshold from pooled leave-credit-out primary scores.",
                    unclassified="Unknown truth never enters optimizer or calibrators. Bracket measured false requests on unknown truth separately. Frames without exact t/t-4 stay outside.",
                    no_live_controller_action=True,gpu=str(device))
    write(args.output/"protocol.json",protocol)
    print(json.dumps(dict(protocol=protocol,sources=[r["proof"] for r in rows+transfer])),flush=True)
    report = {}
    weights = {}
    for arm in ARMS:
        report[arm],weights[arm] = fit_all(rows,transfer,arm,device)
    artifact = args.output/"detector-diagnostic.pt"
    torch.save(weights,artifact)
    write(args.output/"fit.json",dict(protocol=protocol,protocol_sha256=sha(args.output/"protocol.json"),
          primary_custody=[r["proof"] for r in rows],transfer_custody=[r["proof"] for r in transfer],models=report,
          artifact_sha256=sha(artifact),elapsed_seconds=time.monotonic()-started,actor_deployments=0))
    print(json.dumps({a:{k:r[k] for k in ("primary_summary","transfer_summary")} for a,r in report.items()}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent","pilot","expansion","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--transfer",type=Path)
    parser.add_argument("--device",default="cpu")
    run(parser.parse_args())
