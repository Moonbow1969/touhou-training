"""Supervise local Reimu sprite features from exact original camera and XY pairs."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_navigation_auxiliary import CORRECTED, FOLDS, G1, LETTY, SEEDS, load, sources
from scripts.th07_retail_fragment_intake import FRAME, require, sha


NATIVE_PIXELS = 4
SEED = 21771090
UPDATES, PER_GROUP = 320, 2
STUDIES = ("th07-ordinary-contact-train", "th07-ordinary-contact-expansion", "th07-ordinary-contact-ack-pilot",
           "th07-ordinary-contact-fast-read-pilot", "th07-ordinary-contact-fast-read-extension")


class PixelLocator(nn.Module):
    """One shared local receptive field across the original unscaled actor image."""
    def __init__(self):
        super().__init__()
        self.camera = nn.Sequential(
            nn.Conv2d(2, 16, 5, padding=2), nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, images):
        return self.camera(images)[:, 0]


def intake(study):
    g1 = study / "th07-current-contact-g1"
    fit, corrected = (g1 / name for name in ("fit.json", "corrected-six-transfer.json"))
    require(sha(fit) == G1 and sha(corrected) == CORRECTED, "Original in-play camera custody changed")
    before = load(fit)
    observer = {r["seed"]: r for r in before["primary_custody"] + before["transfer_custody"] + load(corrected)["source_originals"]}
    glyph = study / "th07-normal-letty-entry-audit"
    original_glyph = glyph / "original-letty-camera-template.npz"
    receipt = glyph / "camera-template-calibration.json"
    require(sha(receipt) == LETTY and sha(original_glyph) == load(receipt)["template_sha256"], "Original boss witness changed")
    with np.load(original_glyph, allow_pickle=False) as archive:
        templates = archive["name"], archive["tail"]
    registered = {}
    for name in STUDIES:
        directory = study / name
        for lane in load(directory / "protocol.json")["lanes"]:
            require(lane["seed"] not in registered and lane["role"] == "train", "Duplicate or non-TRAIN original")
            registered[lane["seed"]] = directory
    require(tuple(sorted(registered)) == tuple(sorted(observer)) == SEEDS, "Original pixel study has the wrong sources")
    return [sources(registered[seed], observer[seed], None, seed, templates) for seed in SEEDS]


def sample_target(xy):
    height, width = FRAME
    cell = (xy / NATIVE_PIXELS).long()
    cell[:, 0].clamp_(0, width - 1)
    cell[:, 1].clamp_(0, height - 1)
    return cell[:, 1] * width + cell[:, 0]


def optimize(groups, seed, device):
    torch.manual_seed(seed)
    model = PixelLocator().to(device)
    rng = np.random.default_rng(seed)
    adam = torch.optim.AdamW(model.parameters(), lr=.001)
    history = []
    for step in range(UPDATES):
        selected = [(row, rng.integers(len(row["tick"]), size=PER_GROUP)) for row in groups]
        pixels, coords = [torch.from_numpy(np.concatenate([row[name][idx] for row, idx in selected])).to(device)
                          for name in ("pixels", "xy")]
        scores = model(pixels.float() / 255.).flatten(1)
        target = sample_target(coords)
        loss = F.cross_entropy(scores, target)
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
        if step % 40 == 0 or step == UPDATES - 1:
            history.append(dict(step=step + 1, loss=float(loss.detach())))
    return model.eval(), history


def validation(model, row, device):
    decoded = []
    width = FRAME[1]
    with torch.inference_mode():
        for x in torch.from_numpy(row["pixels"]).split(40):
            probabilities = model(x.to(device).float() / 255).flatten(1)
            index = probabilities.argmax(1)
            decoded.append(torch.stack((index % width, index // width), 1).cpu().numpy())
    predicted = (np.concatenate(decoded) + .5) * NATIVE_PIXELS
    error = predicted - row["xy"]
    radius = np.sqrt((error ** 2).sum(1))
    groups = {}
    for key, selected in (("all", np.ones(len(error), dtype=bool)), ("late", row["tick"] >= 4000), ("letty", row["letty"])):
        r = radius[selected]
        if len(r):
            groups[key] = dict(n=len(r), radial_rmse=float(np.sqrt((r * r).mean())), median_pixels=float(np.median(r)),
                               within_12_native_pixels=float((r <= 12).mean()),
                               bias_xy_pixels=error[selected].mean(0).tolist())
    return dict(seed=row["seed"], results=groups)


def run(study, out, device):
    torch.set_num_threads(2)
    started = time.monotonic()
    rows = intake(study)
    out.mkdir(exist_ok=False)
    plan = dict(role="learned pixel localization diagnostic only", physical_originals=SEEDS,
                model_parameters=sum(p.numel() for p in PixelLocator().parameters()), ups=UPDATES, per_source_batch=PER_GROUP,
                role_scope="Only independent authentic TRAIN originals. Pixels alone feed the model. Native XY labels "
                           "are used in supervision. Evaluation groups by original Game Start credit.")
    (out / "protocol.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    folds = []
    for f in range(FOLDS):
        sources = [r for i, r in enumerate(rows) if i % FOLDS != f]
        model, curve = optimize(sources, SEED + f, device)
        outputs = [validation(model, r, device) for r in rows[f::FOLDS]]
        fold = dict(fold=f, fit=curve, validation=outputs)
        folds.append(fold)
        print(json.dumps(fold), flush=True)
    model, final = optimize(rows, SEED + FOLDS, device)
    ckpt = out / "pixel-locator.ts"
    with torch.no_grad():
        torch.jit.trace(model.cpu(), torch.zeros(1, 2, *FRAME)).save(str(ckpt))
    cohort = {}
    for key in ("all", "late", "letty"):
        selected = [p["results"][key] for f in folds for p in f["validation"] if key in p["results"]]
        cohort[key] = dict(original_credits=len(selected), frames=sum(x["n"] for x in selected),
                          equal_credit_rmse=float(np.mean([e["radial_rmse"] for e in selected])),
                          mean_within_12=float(np.mean([e["within_12_native_pixels"] for e in selected])))
    result = dict(plan, folds=folds, source_audits=[r["proof"] for r in rows], cohort=cohort, final=final,
                  model_sha256=sha(ckpt), wall_seconds=time.monotonic() - started)
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(cohort=cohort, model_sha256=sha(ckpt), seconds=result["wall_seconds"])), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(**vars(cli.parse_args()))
