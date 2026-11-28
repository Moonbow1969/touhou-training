"""Fit the stock image encoder without altering the parent policy's decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.audit_th07_normal_letty_reach import load
from scripts.audit_th07_playfield_stock_probe import confusion, scores
from scripts.th07_hud_actor import HUD_SHAPE, STOCK_CLASSES, HudActorCritic
from scripts.th07_retail_fragment_intake import camera_rows, require, sha, table
from scripts.th08_camera_history import reconstruct


SEED = 21750100
EPOCHS = 30
BATCH = 64
ROLES = ("train", "hud-validation")


def source(folder, row, registration, parent_sha):
    files = {name: folder / name for name in (
        "policy-trace.npz", "controls.csv", "applied.csv", "native-input.csv", "finished-game.json", "qualification.json"
    )}
    require(all(sha(path) == row["artifact_sha256"][name] for name, path in files.items()),
            "An original sensor enrollment changed after capture")
    endpoint = load(files["finished-game.json"])
    reset = load(files["qualification.json"])
    require(endpoint["seed"] == row["seed"] and endpoint["role"] == row["role"]
            and endpoint["registration_sha256"] == registration and endpoint["policy_sha256"] == parent_sha
            and endpoint["policy_observation"] == "capture-rgb-stock-hud"
            and endpoint["policy_trace_sha256"] == row["artifact_sha256"]["policy-trace.npz"]
            and reset["source_sha256"]["native-input.csv"] == row["artifact_sha256"]["native-input.csv"],
            "Expected a sealed parent capture with the registered visual HUD packet")
    controls, applied, native = (table(files[name]) for name in ("controls.csv", "applied.csv", "native-input.csv"))
    with np.load(files["policy-trace.npz"], allow_pickle=False) as trace:
        states = camera_rows(native, controls, applied, trace)
        rgb, field = trace["hud_rgb"], trace["frames"]
        require(rgb.dtype == np.uint8 and rgb.shape == (len(controls), *HUD_SHAPE)
                and field.dtype == np.uint8 and field.shape == (len(controls), 112, 96)
                and len(controls) == endpoint["actions"], "Incomplete paired stock and playfield cameras")
    labels = np.column_stack((controls["spares_hud"], controls["bombs_hud"])).astype(np.int64)
    stocks = np.column_stack((states["lives"], states["bombs"])).astype(np.int64)
    require(np.all((labels >= 0) & (labels < STOCK_CLASSES)) and np.all((stocks >= 0) & (stocks < STOCK_CLASSES)),
            "Invalid captured stock count")
    return rgb, field, labels, stocks


def metrics(labels, guessed):
    return {key: scores(confusion(labels[:, i], guessed[:, i], STOCK_CLASSES))
            for i, key in enumerate(("spares", "bombs"))}


def train_decoder(actor, device, train_rgb, train_visible, epochs):
    actor.parent.requires_grad_(False)
    actor.fusion.requires_grad_(False)
    optimizer = torch.optim.AdamW([*actor.hud.parameters(), *actor.stock_classifier.parameters()], lr=.002)
    rgb = torch.from_numpy(train_rgb).to(device).float() / 255
    target = torch.from_numpy(train_visible).to(device)
    weights = []
    for labels in train_visible.T:
        counts = np.bincount(labels, minlength=STOCK_CLASSES)
        inverse = 1 / np.sqrt(np.maximum(counts, 1))
        weights.append(torch.tensor(inverse, device=device, dtype=torch.float32))
    generator = torch.Generator().manual_seed(SEED)
    log = []
    for epoch in range(epochs):
        losses = []
        for index in torch.randperm(len(rgb), generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            prediction = actor.decode_inventory(rgb[index])
            loss = sum(F.cross_entropy(prediction[:, i], target[index, i], weights[i]) for i in range(2))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        log.append(dict(epoch=epoch + 1, updates=len(losses), training_mean_loss=float(np.mean(losses))))
        print(json.dumps(log[-1]), flush=True)
    return log


def fit(manifest_path, registration_path, parent_path, destination, atlas_fit=None):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = load(manifest_path)
    registration = load(registration_path)
    registered = {row["seed"]: row["role"] for row in registration["rows"]}
    parent_sha = sha(parent_path)
    registration_sha = sha(registration_path)
    rows = manifest["rows"]
    require(manifest["registration_sha256"] == registration_sha and registration["policy_sha256"] == parent_sha
            and len(rows) == len(registered) and len({row["seed"] for row in rows}) == len(rows)
            and {row["seed"]: row["role"] for row in rows} == registered and set(registered.values()) == set(ROLES),
            "Training and validation must preserve the entire prospective sensor roster")
    cases = {key: [] for key in ROLES}
    for row in rows:
        data = source(manifest_path.parent / row["folder"], row, registration_sha, parent_sha)
        cases[row["role"]].append((row["seed"], data))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parent = torch.jit.load(str(parent_path), map_location="cpu").eval()
    actor = HudActorCritic(parent).to(device)
    atlas_sha = None
    if atlas_fit is not None:
        weights = atlas_fit / "atlas-initialized.pt"
        atlas_sha = sha(weights)
        atlas = load(atlas_fit / "report.json")
        require(atlas["parent_sha256"] == parent_sha and atlas["checkpoint_sha256"] == atlas_sha,
                "Expected the verified TRAIN image atlas initialization")
        pretrained = torch.load(weights, map_location=device, weights_only=True)
        for name in ("hud", "stock_classifier"):
            subset = {key.removeprefix(name + "."): value for key, value in pretrained.items() if key.startswith(name + ".")}
            getattr(actor, name).load_state_dict(subset)
    train_rgb, _, train_visible, _ = (np.concatenate(part) for part in zip(*(data for _, data in cases["train"]), strict=True))
    log = train_decoder(actor, device, train_rgb, train_visible, EPOCHS)
    actor = actor.to("cpu").eval()
    held_labels, held_preds, held_native, by_credit = [], [], [], []
    all_equal = True
    with torch.inference_mode():
        for seed, (hud, field, visible, native) in cases["hud-validation"]:
            predictions = []
            for lo in range(0, len(hud), 64):
                hi = min(lo + 64, len(hud))
                visual = torch.from_numpy(hud[lo:hi]).float() / 255
                x = torch.from_numpy(reconstruct(field, lo, hi, 1)).float() / 255
                predictions.append(actor.decode_inventory(visual).argmax(-1).numpy())
                all_equal &= all(torch.equal(a, b) for a, b in zip(parent(x), actor(x, visual), strict=True))
            guesses = np.concatenate(predictions)
            held_labels.append(visible)
            held_preds.append(guesses)
            held_native.append(native)
            by_credit.append(dict(seed=seed, cameras=len(hud), visual=metrics(visible, guesses),
                                  same_clock_native=metrics(native, guesses)))
        require(all_equal, "The closed residual must preserve every archived parent logit and value")
        inputs = (torch.from_numpy(reconstruct(field, 0, min(2, len(field)), 1)).float() / 255,
                  torch.from_numpy(hud[:2]).float() / 255)
        compiled = torch.jit.trace(actor, inputs)
    labels, guesses, native = map(np.concatenate, (held_labels, held_preds, held_native))
    validation = metrics(labels, guesses)
    support = {key: dict(train=np.bincount(train_visible[:, i], minlength=STOCK_CLASSES).tolist(),
                         validation=np.bincount(labels[:, i], minlength=STOCK_CLASSES).tolist())
               for i, key in enumerate(("spares", "bombs"))}
    passed = all(m["accuracy"] >= .95 and m["balanced_accuracy"] >= .95 for m in validation.values())
    destination.mkdir(parents=True, exist_ok=False)
    torch.save(actor.state_dict(), destination / "hud-initialized.pt")
    compiled.save(str(destination / "hud-initialized.ts"))
    with torch.inference_mode():
        reloaded = torch.jit.load(str(destination / "hud-initialized.ts"), map_location="cpu")
        require(all(torch.equal(a, b) for a, b in zip(reloaded(*inputs), parent(inputs[0]), strict=True)),
                "Reloaded HUD actor changed the parent")
    report = dict(registration_sha256=registration_sha, source_manifest_sha256=sha(manifest_path), parent_sha256=parent_sha,
                  checkpoint_sha256=sha(destination / "hud-initialized.ts"), device=device, atlas_checkpoint_sha256=atlas_sha,
                  parameters=sum(p.numel() for p in actor.parameters()), training_cameras=len(train_visible),
                  validation_cameras=len(labels), training=log, support=support, held_by_credit=by_credit,
                  held_visual_validation=validation, held_same_clock_native_validation=metrics(native, guesses),
                  parent_action_and_value_bitwise_identical_on_validation=all_equal, validation_observed_class_gate_passed=passed,
                  qualification="Sensor-only initialization. No policy improvement or stock range outside observed classes is established.")
    (destination / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "registration", "parent", "destination"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--atlas-fit", type=Path)
    args = parser.parse_args()
    fit(args.manifest, args.registration, args.parent, args.destination, args.atlas_fit)
