"""Fit movement preferences from signed same-state original TH07 branches."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_stage1_movement_head import hidden
from scripts.th07_retail_fragment_intake import PARENT, require, sha
from scripts.train_th07_direction_safety import HORIZON, SCHEMA, load, verify_binding


UPDATES = 300
BETA = 1.
KL_CAP = .02


def targets(miss):
    preferred, secondary = np.meshgrid(np.flatnonzero(~miss), np.flatnonzero(miss), indexing="ij")
    return torch.from_numpy(np.stack((preferred.ravel(), secondary.ravel()), 1))


def fit(rows, use_visual):
    torch.manual_seed(21772118)
    x = torch.stack([r["x"] for r in rows])
    root = torch.stack([r["logit"] for r in rows]).log_softmax(1)
    centers = x.mean(0)
    scales = x.std(0, unbiased=False).clamp_min(.05)
    visual = (x - centers) / scales if use_visual else torch.zeros_like(x)
    layer = nn.Linear(x.shape[1], 9)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    opt = torch.optim.AdamW(layer.parameters(), lr=.006)
    pair = [targets(r["miss"]) for r in rows]
    records = []
    for step in range(UPDATES):
        delta = layer(visual)
        signed = [delta[i, p[:, 0]] - delta[i, p[:, 1]] for i, p in enumerate(pair)]
        preference = torch.stack([-F.logsigmoid(BETA * d).mean() for d in signed]).mean()
        final = (root + delta).log_softmax(1)
        divergence = (root.exp() * (root - final)).sum(1).mean()
        loss = preference + 6.0 * divergence + .06 * layer.weight.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 75 == 0 or step == UPDATES - 1:
            records.append(dict(iteration=step + 1, DPO=float(preference.detach()), train_kl=float(divergence.detach())))
    return layer.eval(), centers, scales, records


def predict(fit_result, row, use_visual):
    with torch.no_grad():
        layer, center, scale, _ = fit_result
        x = (row["x"] - center) / scale if use_visual else torch.zeros_like(row["x"])
        delta = layer(x)
        old = row["logit"].log_softmax(0)
        for carry in (1., .5, .25, .125, .0625, 0.):
            learned = (old + carry * delta).log_softmax(0)
            kl = float((old.exp() * (old - learned)).sum())
            if kl <= KL_CAP:
                break
        p = targets(row["miss"])
        margins = carry * (delta[p[:, 0]] - delta[p[:, 1]])
        score = (margins > 1e-9).float() + .5 * (margins.abs() <= 1e-9).float()
        safe = torch.from_numpy(~row["miss"])
        return dict(pairwise_nll=float(-F.logsigmoid(BETA * margins).mean()), margin_rank=float(score.mean()),
                    observed_H64_safe_mass=float(learned.exp()[safe].sum()), reference_safe_mass=float(old.exp()[safe].sum()),
                    reference_kl=kl, residual_fraction=carry, n_pairs=len(p))


def run(manifest, manifest_sha256, parent, output):
    torch.set_num_threads(2)
    began = time.monotonic()
    require(sha(manifest) == manifest_sha256 and sha(parent) == PARENT, "An original branch or behavior fingerprint changed")
    plan = load(manifest)
    require(plan["schema"] == SCHEMA and plan["role"] == "train"
            and plan["horizon_native_ticks"] == HORIZON, "Only registered original TRAIN branch decisions can enter")
    data = [verify_binding(row, manifest.parent) for row in plan["rows"]]
    require(len({r["group"] for r in data}) == len(data), "A duplicated original shared its influence")
    originals = torch.jit.load(str(parent), map_location="cpu").eval()
    train = []
    with torch.inference_mode():
        for row in data:
            if not row["miss"].any() or row["miss"].all():
                continue
            x = torch.from_numpy(row["x"][None]).float() / 255
            train.append(dict(group=row["group"], seed=row["seed"], miss=row["miss"], x=hidden(originals, x)[0].clone(),
                              logit=originals(x)[0][0].clone(), real_camera_sha256=row["camera"]))
    require(len(train) >= 3, "Insufficient independent mixed outcomes on original direction branches")
    folds = []
    for i, row in enumerate(train):
        fitting = train[:i] + train[i+1:]
        result = {}
        for name, visual in (("direction-only", False), ("camera", True)):
            fitted = fit(fitting, visual)
            result[name] = dict(held=predict(fitted, row, visual), training_curve=fitted[-1])
        evidence = dict(seed=row["seed"], source_group=row["group"], miss_labels=row["miss"].astype(int).tolist(),
                        camera_sha256=row["real_camera_sha256"], arms=result)
        folds.append(evidence)
        print(json.dumps(evidence), flush=True)
    total = {name: {k: float(np.mean([r["arms"][name]["held"][k] for r in folds]))
                    for k in ("pairwise_nll", "margin_rank", "observed_H64_safe_mass", "reference_safe_mass")}
             for name in ("direction-only", "camera")}
    output.mkdir(exist_ok=False)
    final, center, width, curve = fit(train, True)
    artifact = output / "movement-preference-offline.pt"
    torch.save(dict(weight=final.state_dict(), center=center, scale=width), artifact)
    report = dict(role="offline preference comparison on original TRAIN sources", horizon_native_ticks=HORIZON,
                  original_source_groups=len(data), original_direction_labels=9 * len(data), mixed_source_groups=len(train),
                  total_pair_contrasts=sum(e["arms"]["camera"]["held"]["n_pairs"] for e in folds),
                  manifest_sha256=manifest_sha256, parent_sha256=PARENT, folds=folds, macro_equal_source=total,
                  preference="Same native anchor. Actual no miss by horizon wins over actual miss. "
                             "The reference likelihood ratio cancels to the difference between residual logits.",
                  comparison="DPO-style training with the camera or a direction bias only. "
                             "Pair contrasts share source outcomes and are averaged within each held original.",
                  final_training_curve=curve, offline_checkpoint_sha256=sha(artifact), seconds=time.monotonic() - began)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(total), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "parent", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--manifest-sha256", required=True)
    run(**vars(p.parse_args()))
