"""Train a camera-only spare inventory decoder with original-credit isolation."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.score_th07_ordinary_hud_transfer import COHORTS, data, load, summarize
from scripts.th07_hud_actor import HudActorCritic
from scripts.th07_retail_fragment_intake import PARENT, require, sha


TEST_FOLDER = "th07-ordinary-contact-fast-read-extension"
TEST_SEEDS = (21770633, 21770634, 21770635, 21770636)
SEED = 21770829
EPOCHS = 18


def write(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prior(parent, fit):
    p = torch.jit.load(str(parent), map_location="cpu").eval()
    original = load(fit / "report.json")
    export = fit / "hud-initialized.ts"
    require(sha(parent) == original["parent_sha256"] == PARENT and sha(export) == original["checkpoint_sha256"],
            "Frozen visual inventory initialization changed")
    actor = HudActorCritic(p).eval()
    actor.load_state_dict(torch.jit.load(str(export), map_location="cpu").state_dict())
    return actor


class SpareDecoder(nn.Module):
    def __init__(self, prior):
        super().__init__()
        self.features = deepcopy(prior.hud)
        self.read = nn.Linear(prior.stock_classifier.in_features, 3)
        with torch.no_grad():
            self.read.weight.copy_(prior.stock_classifier.weight[:3])
            self.read.bias.copy_(prior.stock_classifier.bias[:3])

    def forward(self, images):
        return self.read(self.features(images))


def training(study, parent, fit, output, device):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    plan = dict(train={k: list(v) for k, v in COHORTS.items()},
                validation={TEST_FOLDER: list(TEST_SEEDS)}, rank="Normal Reimu A",
                feature="Only the externally certified original 3×16×64 RGB stock HUD. "
                        "Native variables enter as supervised labels only. Prior Bomb decoder is frozen.",
                independent_unit="A complete original Game Start credit.",
                method="Fit a separate spare classifier initialized with the published practice HUD. "
                       "Use identical frozen Bomb classifier for both evaluated outputs.",
                train_epochs=EPOCHS, device=device, parent_sha256=PARENT,
                prior_export_sha256=sha(fit / "hud-initialized.ts"))
    output.mkdir(exist_ok=False)
    write(output / "protocol.json", plan)
    cohorts = [data(study / name, seed) for name, seeds in COHORTS.items() for seed in seeds]
    model = SpareDecoder(prior(parent, fit)).to(device)
    x = torch.from_numpy(np.concatenate([row[0] for row in cohorts])).to(device).float() / 255.
    labels = np.concatenate([row[1][:, 0] for row in cohorts])
    count = np.bincount(labels, minlength=3)
    require(len(count) == 3 and (count > 0).all(), "Insufficient ordinary stock support")
    y = torch.from_numpy(labels).to(device=device, dtype=torch.long)
    weights = torch.from_numpy((count / count.sum()) ** -.5).to(device).float()
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008)
    curve = []
    for epoch in range(EPOCHS):
        losses = []
        for indices in torch.randperm(len(x), generator=rng).split(128):
            j = indices.to(device)
            loss = F.cross_entropy(model(x[j]), y[j], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        row = dict(epoch=epoch + 1, updates=len(losses), loss=float(np.mean(losses)))
        curve.append(row)
        print(json.dumps(row), flush=True)
    clip = output / "ordinary-spare-hud.ts"
    with torch.no_grad():
        torch.jit.trace(model.cpu().eval(), x[:1].cpu()).save(str(clip))
    write(output / "fit.json", dict(protocol_sha256=sha(output / "protocol.json"), train_samples=len(x),
                                    train_class_counts=count.tolist(), inputs=[row[2] for row in cohorts],
                                    model_sha256=sha(clip), learning_curve=curve))


def validation(study, parent, fit, output):
    torch.set_num_threads(2)
    protocol = output / "protocol.json"
    fitted = load(output / "fit.json")
    trained = output / "ordinary-spare-hud.ts"
    plan = load(protocol)
    require(sha(protocol) == fitted["protocol_sha256"] and sha(trained) == fitted["model_sha256"]
            and plan["validation"] == {TEST_FOLDER: list(TEST_SEEDS)}
            and plan["prior_export_sha256"] == sha(fit / "hud-initialized.ts"), "Ordinary validation registration changed")
    original = prior(parent, fit)
    current = torch.jit.load(str(trained), map_location="cpu").eval()
    rows, all_labels, all_original, all_current = [], [], [], []
    for seed in TEST_SEEDS:
        hud, labels, receipt = data(study / TEST_FOLDER, seed)
        prior_guess, current_guess = [], []
        with torch.inference_mode():
            for batch in torch.from_numpy(hud).split(128):
                x = batch.float() / 255.
                base = original.decode_inventory(x).argmax(-1)
                candidate = torch.column_stack((current(x).argmax(-1), base[:, 1]))
                prior_guess.append(base.numpy())
                current_guess.append(candidate.numpy())
        old, new = np.concatenate(prior_guess), np.concatenate(current_guess)
        rows.append(dict(receipt, samples=len(hud), practice=summarize(labels, old), ordinary=summarize(labels, new)))
        all_labels.append(labels)
        all_original.append(old)
        all_current.append(new)
    labels, old, new = map(np.concatenate, (all_labels, all_original, all_current))
    results = dict(protocol_sha256=sha(protocol), valid_samples=len(labels), originals=rows,
                   practice=summarize(labels, old), ordinary=summarize(labels, new))
    write(output / "validation.json", results)
    print(json.dumps({k: {"spares_accuracy": results[k]["spares"]["accuracy"],
                          "bombs_accuracy": results[k]["bombs"]["accuracy"]} for k in ("practice", "ordinary")}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("train", "validate"))
    for name in ("study", "parent", "fit", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    options = cli.parse_args()
    args = options.study, options.parent, options.fit, options.output
    if options.phase == "train":
        training(*args, options.device)
    else:
        validation(*args)
