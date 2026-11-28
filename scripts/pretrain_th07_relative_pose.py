"""Fit a relative direction model's optical pose encoder on older original credits."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.fit_th07_covariate_temporal_sft import dump
from scripts.fit_th07_live_rgb_contact_risk import load_source
from scripts.fit_th07_visual_history_sft import load
from scripts.th07_relative_move_advantage import RelativeMoveAdvantage
from scripts.th07_retail_fragment_intake import require, sha


HELD = (21771253, 21771353)
SEED = 21772130
UPDATES = 800
BATCH_PER_CREDIT = 18


def pose(model, rgb):
    logits = model.pose(model.visual(rgb.float().div(255))).flatten(1)
    return logits.softmax(1) @ model.locations, logits


def pose_loss(model, predicted, logits, xy):
    targets = xy / model.native_scale
    coords = F.smooth_l1_loss(predicted, targets, beta=.04)
    scale = targets.new_tensor([12., 14.])
    nearby = -.5 * ((model.locations[None] - targets[:, None]) * scale / .60).square().sum(2)
    heat = -(nearby.softmax(1) * logits.log_softmax(1)).sum(1).mean()
    return coords + .20 * heat, coords, heat


def at_input(row, mode, device):
    current = row[mode][:, 0].to(device)
    return current if mode == "rgb" else current.expand(-1, 3, -1, -1)


def metrics(estimate, truth):
    distance = np.linalg.norm(estimate - truth, axis=1)
    return dict(rows=len(distance), radial_rmse_px=float(np.sqrt(np.mean(distance**2))),
                median_px=float(np.median(distance)), p90_px=float(np.quantile(distance, .9)),
                within_12_px=float((distance <= 12).mean()))


def train(sources, mode, device):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = RelativeMoveAdvantage().to(device)
    weights = [*model.visual.parameters(), *model.pose.parameters()]
    optimizer = torch.optim.AdamW(weights, lr=.0015, weight_decay=.01)
    data = [(at_input(row, mode, device), torch.from_numpy(row["xy"]).to(device)) for row in sources]
    curve = []
    for i in range(UPDATES):
        draws = [rng.integers(len(rgb), size=BATCH_PER_CREDIT) for rgb, _ in data]
        sample = torch.cat([rgb[indices] for (rgb, _), indices in zip(data, draws, strict=True)])
        xy = torch.cat([xy[indices] for (_, xy), indices in zip(data, draws, strict=True)])
        value, logits = pose(model, sample)
        loss, coords, heatmap = pose_loss(model, value, logits, xy)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 3.)
        optimizer.step()
        if i in (0, UPDATES-1) or (i+1) % 100 == 0:
            item = dict(update=i+1, total=float(loss.detach()), coord=float(coords.detach()), heat=float(heatmap.detach()))
            curve.append(item)
            print(mode, item, flush=True)
    return model.eval(), curve


def verify(sources, model, mode, device):
    results = []
    with torch.inference_mode():
        for row in sources:
            predicted = torch.cat([pose(model, frames)[0] for frames in at_input(row, mode, device).split(256)])
            values = (predicted * model.native_scale).cpu().numpy()
            scope = row["tick"] < 5800
            results.append(dict(credit=row["seed"], metrics=metrics(values, row["xy"]),
                                route=metrics(values[scope], row["xy"][scope])))
    return results


def run(data, output, device):
    began = time.monotonic()
    torch.set_num_threads(2)
    roster = data / "th07-live-rgb-risk-full-roster.json"
    sources = [r for r in load(roster)["cases"] if r["risk_role"] == "train"]
    names = {r["seed"] for r in sources}
    require(len(names) == 8 and set(HELD) <= names and not names.intersection(range(21772121, 21772129)),
            "Optical pretraining must use disjoint earlier original credits")
    output.mkdir(exist_ok=False)
    plan = dict(role="pose-supervision pretraining only, earlier ordinary original train credits",
                roster_sha256=sha(roster), fitter_sha256=sha(Path(__file__)), source_ids=sorted(names),
                held_credits=list(HELD), train_credits=sorted(names-set(HELD)), seed=SEED,
                optimizer="AdamW .0015, weight decay .01, gradient norm cap 3", updates=UPDATES,
                per_credit_batch_rows=BATCH_PER_CREDIT, data="Same physically qualified state0 and causal XY rows for both colors.",
                intervention_information="No branch outcomes or action labels. The nine movement values remain randomly initialized.",
                gate="RGB median radial error <=20 px on both held originals and at least 25 percent lower combined held RMSE than gray.")
    dump(output / "protocol.json", plan)
    original = [load_source(data, item) for item in sources]
    old, held = ([row for row in original if (row["seed"] in HELD) == flag] for flag in (False, True))
    require(all(len(row["xy"]) and np.isfinite(row["xy"]).all() for row in original), "Missing exact native XY")
    print("Original source counts", [(row["seed"],len(row["xy"])) for row in original], flush=True)
    held_results = {}
    for mode in ("gray", "rgb"):
        model, curve = train(old, mode, device)
        evidence = verify(held, model, mode, device)
        fitted = output / f"{mode}-pose-only.pt"
        values = {name: value.detach().cpu() for name, value in model.state_dict().items()
                  if name.startswith(("visual.", "pose."))}
        torch.save(values, fitted)
        held_results[mode] = dict(held=evidence, curve=curve, checkpoint_sha256=sha(fitted))
    gray_rmse, rgb_rmse = [float(np.mean([r["metrics"]["radial_rmse_px"] for r in held_results[mode]["held"]]))
                          for mode in ("gray", "rgb")]
    gate = rgb_rmse <= .75 * gray_rmse and all(r["metrics"]["median_px"] <= 20 for r in held_results["rgb"]["held"])
    report = dict(device=device, study="earlier whole-credit held optical pretraining", protocol_sha256=sha(output/"protocol.json"),
                  train_rows=sum(len(row["xy"]) for row in old), held_rows=sum(len(row["xy"]) for row in held),
                  macro_held_rmse_px=dict(gray=gray_rmse,rgb=rgb_rmse), meets_pretraining_gate=gate,
                  modes=held_results, source_audits=[r["audit"] for r in original], elapsed_seconds=time.monotonic()-began)
    dump(output / "report.json", report)
    print("DONE", report["macro_held_rmse_px"], "qualifies", gate, "elapsed", report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", default="cuda", choices=("cuda","cpu"))
    args = cli.parse_args()
    run(args.data, args.output, args.device)
