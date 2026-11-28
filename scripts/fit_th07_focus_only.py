"""Fit a Focus-only TH07 actor on signed retail Normal Stage 1 TRAIN replays."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.fit_th07_stage1_movement_head import encode
from scripts.th07_retail_bank import training_stages
from scripts.th07_retail_fragment_intake import PARENT, require, sha


FOCUS = slice(9, 11)
POSITIVE_FOCUS = 10
REGULARIZATION = 0.03
EARLY_END = 2000


def collect(model, banks):
    groups = []
    layer = list(model.camera.policy.children())[-1]
    for study, source, index in banks:
        for stage in training_stages(study, source, index, stage_number=1, optimizer_cap=False):
            features, parity = encode(model, stage.images, "cpu")
            with torch.inference_mode():
                focus = layer(features)[:, FOCUS]
                base = (focus[:, 1] - focus[:, 0]).double()
                parent = torch.cat([
                    model(frames.float() / 255)[1]
                    for frames in torch.from_numpy(stage.images[::8]).split(128)
                ])
            torch.testing.assert_close(
                parent[:, 1] - parent[:, 0], base[::8].float(), atol=3e-5, rtol=0,
            )
            target = torch.from_numpy(stage.actions[:, 1].copy()).double()
            early = torch.from_numpy(stage.native_tick < EARLY_END)
            require(early.any() and (~early).any(), "Missing authentic early or later Stage 1 labels")
            groups.append(dict(author=stage.author, features=features.double(), base=base,
                               target=target, early=early, parity=parity,
                               probe=stage.images[::32].copy()))
    require(len(groups) == 8 and len({g["author"].casefold() for g in groups}) == 8,
            "Expected eight distinct authenticated TRAIN authors")
    return groups


def fit(groups, *, visual):
    features = torch.cat([g["features"] for g in groups])
    base = torch.cat([g["base"] for g in groups])
    target = torch.cat([g["target"] for g in groups])
    importance = torch.cat([torch.full_like(g["target"], 1 / len(g["target"])) for g in groups])
    importance /= importance.sum()
    center = (features * importance[:, None]).sum(0)
    scale = ((features - center).square() * importance[:, None]).sum(0).sqrt().clamp_min(0.05)
    basis = (features - center) / scale if visual else features[:, :0]
    weight = torch.zeros(basis.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=80, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-9, tolerance_change=1e-12)
    evaluations = []

    def objective():
        optimizer.zero_grad()
        logits = base + basis @ weight + bias
        loss = (importance * F.binary_cross_entropy_with_logits(logits, target, reduction="none")).sum()
        loss = loss + REGULARIZATION * weight.square().sum() / 2
        loss.backward()
        evaluations.append(float(loss.detach()))
        return loss

    optimizer.step(objective)
    with torch.no_grad():
        residual = weight / scale if visual else torch.zeros_like(scale)
        offset = bias - center @ residual
        prior = (target @ importance).clamp(1e-6, 1 - 1e-6).logit()
    require(bool(torch.isfinite(residual).all()) and bool(torch.isfinite(offset)) and
            evaluations[-1] <= evaluations[0], "Focus optimization failed")
    return residual, offset, prior, dict(objective_first=evaluations[0],
                                         objective_last=evaluations[-1], evaluations=len(evaluations))


def measure(logit, target):
    prob = logit.sigmoid()
    return dict(n=len(target), positives=int(target.sum()), expert_rate=float(target.mean()),
                mean_probability=float(prob.mean()), sampled_rate_error=float((prob.mean()-target.mean()).abs()),
                nll=float(F.binary_cross_entropy_with_logits(logit, target)),
                brier=float((prob-target).square().mean()))


def evaluate(groups):
    folds = {}
    for group in groups:
        train = [g for g in groups if g is not group]
        weight, bias, prior, visual = fit(train, visual=True)
        _, offset, _, intercept = fit(train, visual=False)
        base, target, early = group["base"], group["target"], group["early"]
        logits = dict(parent=base, marginal_prior=prior.expand_as(target),
                      intercept=base + offset, visual=base + group["features"] @ weight + bias)
        summaries = {name: dict(all=measure(value, target), early=measure(value[early], target[early]),
                                later=measure(value[~early], target[~early])) for name, value in logits.items()}
        folds[group["author"]] = dict(metrics=summaries, visual_fit=visual, intercept_fit=intercept)
        print(json.dumps({group["author"]: summaries}), flush=True)
    names = ("parent", "marginal_prior", "intercept", "visual")
    macro = {model: {split: {metric: float(np.mean([
        row["metrics"][model][split][metric] for row in folds.values()
    ])) for metric in ("nll", "brier", "sampled_rate_error", "expert_rate", "mean_probability")}
            for split in ("all", "early", "later")} for model in names}
    wins = {baseline: sum(row["metrics"]["visual"]["all"]["nll"] < row["metrics"][baseline]["all"]["nll"]
                          for row in folds.values()) for baseline in names[:-1]}
    return folds, macro, wins


def freeze(parent, groups, weight, bias, output):
    before = torch.jit.load(str(parent), map_location="cpu").eval()
    fitted = torch.jit.load(str(parent), map_location="cpu").eval()
    layer = list(fitted.camera.policy.children())[-1]
    with torch.no_grad():
        layer.weight[POSITIVE_FOCUS].add_(weight.to(layer.weight.dtype))
        layer.bias[POSITIVE_FOCUS].add_(bias.to(layer.bias.dtype))
    fitted.save(str(output))
    saved = torch.jit.load(str(output), map_location="cpu").eval()
    frozen = dict(before.named_parameters())
    for name, actual in saved.named_parameters():
        expected = frozen.pop(name)
        if name in ("camera.policy.7.weight", "camera.policy.7.bias"):
            mask = torch.arange(len(expected)) != POSITIVE_FOCUS
            actual, expected = actual[mask], expected[mask]
        require(torch.equal(actual, expected), f"Frozen parameter changed: {name}")
    require(not frozen, "Missing parent parameters")
    cameras = torch.from_numpy(np.concatenate([g["probe"] for g in groups])).float().div_(255)
    maximum_difference = 0.0
    with torch.inference_mode():
        for batch in cameras.split(128):
            reference, candidate = before(batch), saved(batch)
            require(all(torch.equal(reference[i], candidate[i]) for i in (0, 2, 3, 4)),
                    "Movement, Shoot, Bomb, or value changed")
            require(torch.equal(reference[1][:, 0], candidate[1][:, 0]), "Focus-off row changed")
            maximum_difference = max(maximum_difference, float((reference[1]-candidate[1]).abs().max()))
    require(maximum_difference > 0, "The Focus logit did not change")
    return dict(sha256=sha(output), compared_native_camera_rows=len(cameras),
                bit_identical=["movement", "Shoot", "Bomb", "value", "Focus-off logit"],
                maximum_focus_logit_change=maximum_difference)


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def run(parent, banks, out):
    require(sha(parent) == PARENT, "Frozen original actor changed")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    out.mkdir(parents=True)
    protocol = dict(role="train", code_sha256=sha(Path(__file__)), parent_sha256=PARENT,
                    bank_index_sha256=[row[2] for row in banks], early_native_ticks=[0, EARLY_END],
                    objective="Author-balanced next native tick Focus binary log loss, with an L2 penalty on visual residual weights",
                    optimizer="deterministic double precision full-batch L-BFGS",
                    visual_ridge=REGULARIZATION, torch_version=str(torch.__version__),
                    comparison="Leave one TRAIN replay author out, evaluate parent, label marginal, scalar parent intercept and visual parent residual",
                    native_gate="Visual improves author macro overall NLL versus all controls, wins versus the intercept in at least 6 of 8 authors, improves parent early calibration, and improves overall macro Brier versus the scalar intercept.")
    write(out / "protocol.json", protocol)
    print(json.dumps(protocol), flush=True)
    model = torch.jit.load(str(parent), map_location="cpu").eval()
    groups = collect(model, banks)
    folds, macro, wins = evaluate(groups)
    passed = (all(macro["visual"]["all"]["nll"] < macro[name]["all"]["nll"] for name in wins)
              and wins["intercept"] >= 6
              and macro["visual"]["early"]["sampled_rate_error"] < macro["parent"]["early"]["sampled_rate_error"]
              and macro["visual"]["all"]["brier"] < macro["intercept"]["all"]["brier"])
    fits = {}
    for name, visual in (("focus-intercept", False), ("focus-visual", True)):
        weight, bias, _, diagnostics = fit(groups, visual=visual)
        fits[name] = dict(fit=diagnostics, export=freeze(parent, groups, weight, bias, out / (name + ".ts")))
    report = dict(protocol=protocol, unique_camera_decisions=sum(len(g["target"]) for g in groups),
                  maximum_encoder_parity_error=max(g["parity"] for g in groups), folds=folds, macro=macro,
                  visual_nll_wins_out_of_8=wins, fitted=fits, eligible_for_native_visual_pilot=passed,
                  elapsed_seconds=time.monotonic()-started)
    write(out / "fit.json", report)
    print(json.dumps(dict(macro=macro, wins=wins, native_gate=passed)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank", nargs=3, action="append", required=True, metavar=("STUDY", "SOURCE", "SHA256"))
    args = parser.parse_args()
    run(args.parent, args.bank, args.output)
