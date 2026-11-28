"""Rank a frozen TH07 parent's Bomb probabilities on registered, physically classified human inputs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Hash mismatch for {path.name}")


def native_rows(case, words):
    """Use the original clock only when both independently decoded replay words match."""
    raw = np.loadtxt(case / "inventory-native.csv", delimiter=",", skiprows=1, dtype=np.int64)
    valid = raw[(raw[:, 0] >= 2) & (raw[:, 0] <= len(words)) &
                (raw[:, 7] == 1) & (raw[:, 8] == 0) & (raw[:, 9] == 0) & (raw[:, 10] > 0)]
    ticks = valid[:, 0]
    valid = valid[(valid[:, 1] == words[ticks - 1]) & (valid[:, 2] == words[ticks - 2])]
    return {int(row[0]): row for row in valid}


def main(protocol_file, source, policy, output, require_raw):
    protocol = load(protocol_file)
    require_digest(policy, protocol["policy_sha256"])
    require_digest(source / "qualified-train.json", protocol["source_manifest_sha256"])
    require_digest(source / "physical-bomb-source-summary.json", protocol["source_summary_sha256"])
    manifest = load(source / "qualified-train.json")
    if [row["source_id"] for row in manifest["rows"]] != protocol["enrolled_ids"]:
        raise ValueError("Registered authors changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = torch.jit.load(str(policy), map_location="cpu").eval()
    events = []
    provenance = []
    for receipt in manifest["rows"]:
        case = source / receipt["native_path"]
        slot = receipt["source_id"]
        require_digest(case / "resource-proof.json", receipt["case_receipt_sha256"])
        require_digest(case / "source-audit.json", receipt["camera_receipt_sha256"])
        require_digest(case / "native-bomb-labels.npz", receipt["resource_label_sha256"])
        audit = load(case / "source-audit.json")
        proof = load(case / "resource-proof.json")
        require_digest(case / "inventory-native.csv", proof["native_log_sha256"])
        require_digest(source / "enrollments" / f"{slot}.json", proof["enrollment_sha256"])
        require_digest(source / "protocol.json", proof["base_protocol_sha256"])
        for name, expected in audit["artifacts_sha256"].items():
            require_digest(case / name, expected)
        raw_replay = case / "th7_01.rpy"
        if require_raw or raw_replay.exists():
            require_digest(raw_replay, receipt["original_replay_sha256"])
        if any(note["role"] != "train" for note in (audit, proof, receipt)):
            raise ValueError("Only original TRAIN authors qualify")
        provenance.append(dict(author=proof["author"],source_id=slot,
                               source_record_sha256=receipt["case_receipt_sha256"],
                               original_replay_sha256=receipt["original_replay_sha256"],
                               raw_replay_sha_verified=raw_replay.exists(), camera_artifacts_verified=len(audit["artifacts_sha256"])))
        with np.load(case / "positions.npz", allow_pickle=False) as arrays:
            ticks=arrays["native_tick"]
            stages=arrays["live_stage"]
            row_for_window=arrays["causal_pair_rows"]
            actions=arrays["action_next_fourheads"]
            words=arrays["stage_replay_words"]
        with np.load(case / "native-bomb-labels.npz",allow_pickle=False) as labels:
            spend=labels["actual_native_bomb_spend"]
            verified=labels["verified_actual_spend_label"]
            if not np.array_equal(labels["aligned_camera_rows"], row_for_window) or not np.array_equal(labels["human_requested_X"],actions[:,3]):
                raise ValueError("Native labels and camera index disagree")
        with gzip.open(case / "gray.raw.gz", "rb") as stream:
            frames=np.frombuffer(stream.read(), dtype=np.uint8).reshape(len(ticks),112,96)
        state=native_rows(case, words)
        observed=np.array(sorted(state))
        event_ticks=np.array([event["native_first_consumed_tick"] for event in proof["source_x_events"]])
        window_at={int(ticks[row]): index for index,row in enumerate(row_for_window)}

        def usable_image(index):
            row=int(row_for_window[index])
            return row>0 and stages[row]==stages[row-1]==1 and ticks[row]-ticks[row-1]==4

        def predict(index):
            row=int(row_for_window[index])
            tick=int(ticks[row])
            current=torch.from_numpy(frames[row].copy()).float()/255
            previous=torch.from_numpy(frames[row-1].copy()).float()/255
            image=torch.stack((current,(current-previous).abs())).unsqueeze(0)
            with torch.inference_mode():
                logits=model(image)
                if len(logits)!=5 or [tuple(z.shape) for z in logits]!=[(1,9),(1,2),(1,2),(1,2),(1,1)] or not all(z.isfinite().all() for z in logits):
                    raise ValueError("Unexpected policy interface")
                probabilities=[head[0].softmax(0) for head in logits[:4]]
            action=actions[index].tolist()
            return dict(camera_tick=tick,previous_camera_tick=int(ticks[row-1]),
                        camera_sha256=hashlib.sha256(frames[row].tobytes()).hexdigest(),
                        previous_camera_sha256=hashlib.sha256(frames[row-1].tobytes()).hexdigest(),
                        replay_action_move_focus_shoot_X=action,next_four_replay_words=words[tick:tick+4].tolist(),
                        p_bomb=float(probabilities[3][1]),p_human_direction=float(probabilities[0][action[0]]),
                        most_likely_direction=int(probabilities[0].argmax()),p_focus=float(probabilities[1][1]),
                        p_shoot=float(probabilities[2][1]),pre_action_stock=state[tick][3:5].tolist() if tick in state else None)

        for event in proof["source_x_events"]:
            rec=dict(author=proof["author"],class_name=event["activation_class"],
                     original_X_tick=event["native_first_consumed_tick"],source_index=event["source_input_index"],
                     model_image=None,controls=[],control_percentile=None,bomb_score_rank_descending=None)
            events.append(rec)
            if len(event["fit_row"])!=1 or not usable_image(event["fit_row"][0]):
                rec["missing_reason"]="Exact registered pre-action image pair unavailable"
                continue
            index=event["fit_row"][0]
            score=rec["model_image"]=predict(index)
            tick=score["camera_tick"]
            if not verified[index] or not actions[index,3] or int(spend[index])!=int(event["activation_class"]=="verified_native_bomb_spend"):
                raise ValueError("Event label does not match registered physical onset")
            if tick not in state or state[tick][4]<=0:
                rec["missing_reason"]="Exact positive pre-action stock unavailable"
                continue
            used=set()
            for offset in protocol["control_offsets_preceding_original_ticks"]:
                target=tick-offset
                matches=[]
                for ct in range(target-8,target+9):
                    ci=window_at.get(ct)
                    if ct in used or ci is None or not usable_image(ci) or ct not in state:
                        continue
                    if not (verified[ci] and spend[ci]==0 and actions[ci,3]==0) or np.any(words[ct:ct+4]&2):
                        continue
                    if not np.array_equal(state[ct][3:5],state[tick][3:5]) or any((event_ticks>=ct-180)&(event_ticks<=ct)):
                        continue
                    prior=int(np.searchsorted(observed,ct-180,side="right"))-1
                    if prior<0 or state[int(observed[prior])][6]!=state[ct][6]:
                        continue
                    matches.append(ct)
                if matches:
                    choice=min(matches,key=lambda ct:(abs(ct-target),ct))
                    used.add(choice)
                    control=predict(window_at[choice])
                    control["registered_target_tick"]=target
                    rec["controls"].append(control)
            controls=np.array([c["p_bomb"] for c in rec["controls"]])
            if len(controls)>=4:
                p=score["p_bomb"]
                rec["control_percentile"]=float(np.mean((controls<p)+.5*(controls==p)))
                rec["bomb_score_rank_descending"]=float(1+np.count_nonzero(controls>p)+.5*np.count_nonzero(controls==p))
                rec["median_control_p_bomb"]=float(np.median(controls))

    summary={}
    for cls in ["verified_native_bomb_spend","verified_X_without_native_bomb_spend"]:
        group=[r for r in events if r["class_name"]==cls]
        ranked=[r for r in group if r["control_percentile"] is not None]
        authors=sorted({r["author"] for r in ranked})
        author_percentiles={name:float(np.mean([r["control_percentile"] for r in ranked if r["author"]==name])) for name in authors}
        summary[cls]=dict(total=len(group),scored_images=sum(r["model_image"] is not None for r in group),ranked=len(ranked),
                          controls=sum(len(r["controls"]) for r in ranked),author_mean_percentiles=author_percentiles,
                          event_mean_percentile=float(np.mean([r["control_percentile"] for r in ranked])) if ranked else None,
                          equally_weighted_author_percentile=float(np.mean(list(author_percentiles.values()))) if authors else None)
    report=dict(protocol_sha256=digest(protocol_file),actual_policy_sha256=digest(policy),torch_version=str(torch.__version__),
                source_provenance=provenance,summary=summary,events=events)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("protocol","source","policy","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--require-raw-replays",action="store_true")
    args=p.parse_args()
    main(args.protocol,args.source,args.policy,args.output,args.require_raw_replays)
