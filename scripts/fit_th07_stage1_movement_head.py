"""Freeze the original TH07 policy except for its nine movement-logit rows."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.audit_th07_movement_fire import HUMAN_INDEX, TRAIN_AUTHORS
from scripts.audit_th07_normal_letty_reach import SOURCE_SEEDS, load, write
from scripts.th07_retail_bank import training_stages
from scripts.th07_retail_fragment_intake import PARENT, frame_pairs, require, sha


SEED = 21750800
EPOCHS = 10
STEPS_PER_EPOCH = 40
LEARNING_RATE = 0.0003
DEMONSTRATION_PER_STRATUM = 12
PARENT_CAMERAS_PER_CREDIT = 4
ROUTE_START = 4000
POST_ENTRY_TICKS = 1000
TRAINING_RETAIN_KL = 1.0


def hidden(model, x):
    layers = list(model.camera.policy.children())
    z = layers[1](layers[0](model.camera.spatial(x)))
    require(z.shape[-2:] == (28, 24), "Wrong frozen TH07 visual feature shape")
    z = z.reshape(x.size(0), z.size(1), 7, 4, 6, 4).mean(dim=(3, 5))
    for layer in layers[3:-1]:
        z = layer(z)
    return z


def encode(model, images, device):
    features = []
    maximum_difference = 0.0
    with torch.inference_mode():
        last = list(model.camera.policy.children())[-1]
        for batch in torch.from_numpy(images).split(128):
            x = batch.to(device).float() / 255
            z = hidden(model, x)
            maximum_difference = max(float((model(x)[0] - last(z)[:, :9]).abs().max()), maximum_difference)
            features.append(z.cpu())
    require(maximum_difference < 3e-5, "Trainable movement feature does not match native forward")
    return torch.cat(features), maximum_difference


def expert_features(model, study, archives, visual_audit, device):
    by_author = {row["source_id"]: row for row in visual_audit["human_rows"]}
    stages = {}
    maximum_difference = 0.0
    for source in training_stages(study, archives, HUMAN_INDEX, stage_number=1, optimizer_cap=False):
        entry = by_author[source.source_id]["sampled_native_letty_name_entry"]
        require(entry is not None, "A Stage 1 expert lacks independently verified Letty entry")
        pre = np.flatnonzero((source.native_tick >= ROUTE_START) & (source.native_tick < entry))
        near = np.flatnonzero((source.native_tick >= entry) & (source.native_tick < entry + POST_ENTRY_TICKS))
        require(min(len(pre), len(near)) >= 128, "A signed author has too few late route or approach labels")
        data = []
        for indices in (pre, near):
            features, parity = encode(model, source.images[indices], device)
            maximum_difference = max(maximum_difference, parity)
            counts = (features, torch.from_numpy(source.actions[indices, 0]), source.native_tick[indices])
            data.append(counts)
        stages[source.source_id] = data
    require(tuple(sorted(stages)) == TRAIN_AUTHORS, "Movement fit unexpected TRAIN authors")
    return stages, maximum_difference


def early_camera_anchor(model, release, credits, device):
    shots, parity = [], []
    members = load(release)["member_sha256"]
    for seed in SOURCE_SEEDS:
        folder = credits / f"{seed}-parent"
        path = folder / "policy-trace.npz"
        require(sha(path) == members[f"{folder.name}/{path.name}"], "Frozen parent early camera changed")
        with np.load(path, allow_pickle=False) as data:
            ticks = data["native_tick"]
            eligible = np.flatnonzero((ticks > ticks[0]) & (ticks < ROUTE_START))
            chosen = eligible[np.linspace(0, len(eligible)-1, min(128, len(eligible))).astype(np.int64)]
            frames = data["frames"]
            exact = frame_pairs(frames[chosen], frames[chosen-1]).mul_(255).round_().to(torch.uint8).numpy()
            features, error = encode(model, exact, device)
            shots.append(features)
            parity.append(error)
    return shots, max(parity)


def fit_head(frozen_layer, strata, preserve, device):
    weight = frozen_layer.weight[:9].detach()
    bias = frozen_layer.bias[:9].detach()
    rng = torch.Generator().manual_seed(SEED)
    head = nn.Linear(128, 9).to(device)
    with torch.no_grad():
        head.weight.copy_(weight)
        head.bias.copy_(bias)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    log = []
    for epoch in range(1, EPOCHS + 1):
        order = hashlib.sha256()
        totals = torch.zeros(2, device=device)
        for step in range(STEPS_PER_EPOCH):
            move, target, anchor = [], [], []
            for rows, labels, ticks in strata:
                index = torch.randint(len(rows), (DEMONSTRATION_PER_STRATUM,), generator=rng)
                order.update(ticks[index.numpy()].astype("<i8").tobytes())
                move.append(rows[index])
                target.append(labels[index])
            for rows in preserve:
                index = torch.randint(len(rows), (PARENT_CAMERAS_PER_CREDIT,), generator=rng)
                order.update(index.numpy().astype("<i8").tobytes())
                anchor.append(rows[index])
            expert = torch.cat(move).to(device)
            label = torch.cat(target).to(device)
            policy = torch.cat(anchor).to(device)
            imitate = F.cross_entropy(head(expert), label)
            teacher = F.linear(policy, weight, bias).softmax(-1)
            drift = F.kl_div(head(policy).log_softmax(-1), teacher, reduction="batchmean")
            optimizer.zero_grad(set_to_none=True)
            (imitate + TRAINING_RETAIN_KL * drift).backward()
            optimizer.step()
            totals += torch.stack((imitate.detach(), drift.detach()))
        mean_ce, mean_kl = (totals / STEPS_PER_EPOCH).tolist()
        log.append(dict(epoch=epoch, ordered_rows_sha256=order.hexdigest(), mean_movement_ce=mean_ce,
                        mean_original_early_prediction_kl=mean_kl))
    return head, log


def stats(p, target):
    return dict(windows=len(target), movement_accuracy=float((p.argmax(-1) == target).float().mean()),
                movement_nll=float(F.cross_entropy(p, target)),
                sampled_moving_probability=float((1 - p.softmax(-1)[:, 4]).mean()))


def compare_fold(model, head, author_rows, device):
    original = list(model.camera.policy.children())[-1]
    result = {}
    with torch.inference_mode():
        for phase, (x, y, ticks) in zip(("late_before_name", "first_1000_ticks_after_name"), author_rows, strict=True):
            x = x.to(device)
            y = y.to(device)
            a = original(x)[:, :9]
            b = head(x)
            result[phase] = dict(first_tick=int(ticks[0]), last_tick=int(ticks[-1]),
                                 frozen=stats(a, y), fitted=stats(b, y))
    return result


def freeze_actor(model, head, parent, study, archives, output, device):
    layer = list(model.camera.policy.children())[-1]
    with torch.no_grad():
        layer.weight[:9].copy_(head.weight)
        layer.bias[:9].copy_(head.bias)
    model.to("cpu").save(str(output))
    before = torch.jit.load(str(parent), map_location="cpu").eval()
    after = torch.jit.load(str(output), map_location="cpu").eval()
    unchanged = {n: p for n, p in before.named_parameters()}
    permitted = {"camera.policy.7.weight", "camera.policy.7.bias"}
    for name, later in after.named_parameters():
        original = unchanged.pop(name)
        compare = slice(9, None) if name in permitted else slice(None)
        require(torch.equal(original[compare], later[compare]), f"Frozen original weight changed: {name}")
    require(not unchanged, "Exported architecture lost parameters")
    checked = 0
    max_move_delta = 0.0
    with torch.inference_mode():
        for source in training_stages(study, archives, HUMAN_INDEX, stage_number=1, optimizer_cap=False):
            for frames in torch.from_numpy(source.images[::8]).split(128):
                x = frames.float() / 255
                a, b = before(x), after(x)
                require(all(torch.equal(z, w) for z, w in zip(a[1:], b[1:], strict=True)),
                        "Focus, Shoot, Bomb, or value output changed despite frozen parameters")
                max_move_delta = max(max_move_delta, float((b[0] - a[0]).abs().max()))
                checked += len(x)
    require(max_move_delta > 0, "Pilot failed to update movement logits")
    return dict(checked_actual_camera_rows=checked, bit_identical=["Focus", "Shoot", "Bomb", "critic"],
                maximum_movement_logit_delta=max_move_delta)


def run(study, archives, early_release, credits, audit, parent, out, *, device="cpu"):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
    started = time.monotonic()
    original = load(audit)
    require(original["role"] == "train" and original["human_index_sha256"] == HUMAN_INDEX
            and sha(parent) == original["normal_parent_policy_sha256"] == PARENT
            and sha(early_release) == original["native_normal_release_sha256"], "Frozen model/source audit changed")
    out.mkdir(parents=True, exist_ok=False)
    model = torch.jit.load(str(parent), map_location=device).eval()
    frozen_layer = list(model.camera.policy.children())[-1]
    authors, expert_error = expert_features(model, study, archives, original, device)
    early, early_error = early_camera_anchor(model, early_release, credits, device)
    strata = [phase for author in TRAIN_AUTHORS for phase in authors[author]]
    result = dict(role="train", seed=SEED, audit_sha256=sha(audit), parent_policy_sha256=sha(parent),
                  human_index_sha256=HUMAN_INDEX, early_original_release_sha256=sha(early_release),
                  code_sha256=sha(Path(__file__)), optimizer_device=device, torch_version=torch.__version__,
                  author_role="Four TRAIN authors; fold checks are diagnostics only; no eligible held input was loaded.",
                  train_native_strata_n={str(author): [len(row[0]) for row in group] for author, group in authors.items()},
                  early_train_cameras_n=sum(map(len, early)), max_feature_replay_error=max(expert_error, early_error),
                  fit_hyperparameters=dict(epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH, lr=LEARNING_RATE,
                                           kl_beta=TRAINING_RETAIN_KL, examples_per_author_phase=DEMONSTRATION_PER_STRATUM,
                                           examples_per_original_early_credit=PARENT_CAMERAS_PER_CREDIT,
                                           start_tick=ROUTE_START, post_entry_cap=POST_ENTRY_TICKS))
    print("FROZEN_SCOPE", json.dumps(result), flush=True)
    head, result["final_fit_epochs"] = fit_head(frozen_layer, strata, early, device)
    result["leave_one_train_author_out"] = {}
    for author in TRAIN_AUTHORS:
        fold = [p for other in TRAIN_AUTHORS if other != author for p in authors[other]]
        held_form, _ = fit_head(frozen_layer, fold, early, device)
        result["leave_one_train_author_out"][str(author)] = compare_fold(model, held_form, authors[author], device)
        print("TRAIN_AUTHOR_DIAGNOSTIC", author, json.dumps(result["leave_one_train_author_out"][str(author)]), flush=True)
    path = out / "policy.ts"
    result["native_original_export"] = freeze_actor(model, head, parent, study, archives, path, device)
    result["fingerprint"] = sha(path)
    result["training_wall_seconds"] = time.monotonic() - started
    write(out / "fit.json", result)
    print("SEALED", result["fingerprint"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "archives", "early_release", "credits", "audit", "parent", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(cli.parse_args()))
