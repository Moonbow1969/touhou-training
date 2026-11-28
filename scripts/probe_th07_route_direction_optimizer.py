"""Exercise the native RGB direction optimizer on one verified engineering snapshot."""

import argparse
import hashlib
from pathlib import Path
import struct
import tarfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.fit_th07_covariate_temporal_sft import dump
from scripts.fit_th07_visual_history_sft import load
from scripts.th07_relative_move_advantage import RelativeMoveAdvantage, center_actions
from scripts.th07_retail_fragment_intake import require, sha


def run(root, output, device):
    began = time.monotonic()
    proof = load(root / "independent-mechanism-readout.json")
    archive = root / "native-five-branches.tar.gz"
    require(proof["seed"] == 21772101 and proof["archive"] == sha(archive)
            and proof["native_control_engineering_admission"] and proof["strict_joint_pixel_agreement"]
            and proof["scientific_training_labels"] == 0, "Unexpected engineering source")
    anchor = proof["anchor"]
    with tarfile.open(archive) as source:
        camera = np.frombuffer(source.extractfile("prefix/cameras.bin").read(), dtype=np.uint8).reshape(-1, 46272)
    pixels = camera[-1, 13824:46080].reshape(1, 3, 112, 96)
    require(hashlib.sha256(pixels.tobytes()).hexdigest() == anchor["rgb_sha256"], "Anchor RGB no longer matches source")
    rgb = torch.from_numpy(pixels.copy()).to(device)
    pose = anchor["phase_pair"][-1]
    true_xy = [struct.unpack("<f", struct.pack("<i", pose[key]))[0] for key in ("x_bits", "y_bits")]
    xy = torch.tensor([true_xy], device=device)
    dirs = {"move-up": 1, "move-left": 3, "move-right": 5}
    outcomes = [proof["branches"][arm]["first_contact_tick"] - anchor["tick"] for arm in dirs]
    targets = center_actions(torch.tensor([outcomes], device=device, dtype=torch.float32) / 160)
    torch.manual_seed(21772101)
    torch.set_num_threads(2)
    model = RelativeMoveAdvantage().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    output.mkdir(exist_ok=False)
    curve = []
    for i in range(160):
        estimate, position, _ = model(rgb)
        direction = F.smooth_l1_loss(center_actions(estimate[:, list(dirs.values())]), targets, beta=.1)
        localization = F.smooth_l1_loss(position/model.native_scale, xy/model.native_scale, beta=.05)
        loss = direction + .5 * localization
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i in (0, 19, 39, 79, 119, 159):
            value = dict(step=i+1, direction_loss=float(direction.detach()), position_loss=float(localization.detach()))
            curve.append(value)
            print(value, flush=True)
    model.eval()
    with torch.inference_mode():
        estimate, position, _ = model(rgb)
    actual = estimate[0, list(dirs.values())].cpu().tolist()
    artifact = output / "engineering-only.pt"
    torch.save(model.to("cpu").state_dict(), artifact)
    report = {"role": "one source optimization plumbing only", "sources": 1, "held_sources": 0,
              "scientific_training_anchors": 0, "probe_label_arms": len(dirs), "no_policy_deployed": True,
              "original_receipt_sha256": sha(root / "independent-mechanism-readout.json"), "native_archive_sha256": sha(archive),
              "original_rgb_sha256": anchor["rgb_sha256"], "exact_anchor_tick": anchor["tick"],
              "true_contact_free_ticks": dict(zip(dirs, outcomes, strict=True)), "output": dict(zip(dirs, actual, strict=True)),
              "values_order_matches_same_training_anchor": np.argsort(outcomes).tolist() == np.argsort(actual).tolist(),
              "native_xy": true_xy, "estimated_xy_for_same_training_image": position[0].cpu().tolist(),
              "optimizer_steps": 160, "curves": curve, "device": device, "artifact_sha256": sha(artifact),
              "elapsed_seconds": time.monotonic() - began}
    dump(output / "report.json", report)
    print(report["values_order_matches_same_training_anchor"], report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    run(args.source, args.output, args.device)
