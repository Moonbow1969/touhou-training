"""Measure frozen-action distribution sensitivity to two causal camera tapes."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from scripts.score_th07_held_practice import load, save
from scripts.score_th07_ordinary_shadow import CAMERA_BYTES, CASE, LEGACY_BYTES, META
from scripts.th07_retail_fragment_intake import PARENT, require, sha


HEADS = ("movement", "focus", "shoot", "bomb")


def payload(path):
    raw = path.read_bytes()
    require(len(raw) == META.size + CAMERA_BYTES, "Invalid original synchronized frame")
    return raw[META.size:META.size+LEGACY_BYTES]


def normalize(cameras, tick):
    now = np.frombuffer(cameras[tick], dtype=np.uint8).copy().reshape(112,96)
    previous = np.frombuffer(cameras[tick-4], dtype=np.uint8).copy().reshape(112,96)
    x, old = torch.from_numpy(now).float()/255, torch.from_numpy(previous).float()/255
    return torch.stack((x,(x-old).abs()))


def joint(probabilities):
    return torch.einsum("bi,bj,bk,bl->bijkl", *probabilities).reshape(len(probabilities[0]), -1)


def audit(study, model, output, seed=None):
    require(sha(model) == PARENT, "Frozen original actor changed")
    witness = study/("original-shadow-result.json" if seed is None else f"shadow-{seed}-result.json")
    result = load(witness)
    case = study/"raw"/(CASE if seed is None else f"{seed}-parent")
    newest, legacy = {}, {}
    camera = {}
    if result["exact_original_controls"]:
        with np.load(case/"policy-trace.npz", allow_pickle=False) as trace:
            camera = {int(t):row.tobytes() for t,row in zip(trace["native_tick"],trace["frames"],strict=True)}
    for row in result["decisions"]:
        if not row["paired"] or not result["exact_original_controls"]:
            continue
        t = row["native_tick"]
        gray = payload(case/"presentation-shadow"/f"slot-{row['target_ordinal']:03d}.bin")
        require(hashlib.sha256(gray).hexdigest() == row["synchronized_gray_sha256"]
                and hashlib.sha256(camera[t]).hexdigest() == row["ordinary_gray_sha256"],
                "Original paired camera changed after chronology scoring")
        newest[t],legacy[t] = gray,camera[t]
    ticks = sorted(t for t in legacy if t-4 in legacy)
    records = []
    if ticks:
        torch.set_num_threads(1)
        actor = torch.jit.load(str(model),map_location="cpu").eval()
        old_input = torch.stack([normalize(legacy,t) for t in ticks])
        new_input = torch.stack([normalize(newest,t) for t in ticks])
        with torch.inference_mode():
            old = [part.double().softmax(1) for part in actor(old_input)[:4]]
            new = [part.double().softmax(1) for part in actor(new_input)[:4]]
            tv = torch.stack([(a-b).abs().sum(1)/2 for a,b in zip(old,new,strict=True)], dim=1)
            whole = (joint(old)-joint(new)).abs().sum(1)/2
            mode_changed = torch.stack([a.argmax(1) != b.argmax(1) for a,b in zip(old,new,strict=True)], dim=1)
        for i,t in enumerate(ticks):
            records.append(dict(native_tick=t, tensor_changed=not torch.equal(old_input[i],new_input[i]),
                                joint_action_total_variation=float(whole[i]),
                                per_head_total_variation=dict(zip(HEADS,tv[i].tolist(),strict=True)),
                                head_argmax_changed=dict(zip(HEADS,mode_changed[i].tolist(),strict=True))))
    eligible = max(0,result["registered_windows"]-1)
    total_tv = sum(row["joint_action_total_variation"] for row in records)
    unknown = eligible-len(records)
    report = dict(role="train", model_sha256=PARENT, original_witness_sha256=sha(witness),
                  scope="Frozen actor on actual same-pass cameras. Each temporal input requires original t and t−4 in both methods.",
                  physical_originals=1, registered_temporal_windows=eligible, exact_paired_inputs=len(records),
                  changed_inputs=sum(row["tensor_changed"] for row in records),
                  unknown_temporal_windows=unknown, point_mean_joint_tv=total_tv/len(records) if records else None,
                  bound_over_registered=[total_tv/eligible,(total_tv+unknown)/eligible] if eligible else None,
                  maximum_joint_tv=max((r["joint_action_total_variation"] for r in records),default=None),
                  comparison="Open-loop total variation measures how the frozen actor's probabilities change on paired observed inputs.",
                  rows=records)
    save(output,report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study","model","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--seed",type=int)
    audit(**vars(cli.parse_args()))
