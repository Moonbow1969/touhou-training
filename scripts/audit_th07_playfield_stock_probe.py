"""Measure visible-stock predictability from frozen playfield features on held credits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_th07_normal_letty_reach import SOURCE_SEEDS, load
from scripts.th07_retail_fragment_intake import PARENT, camera_rows, require, sha, table
from scripts.th08_camera_history import reconstruct
from scripts.train_full_resolution_camera_ppo import CameraActorCritic, CameraPolicy


def examples(path, source, model, device):
    names = ("controls.csv", "native-input.csv", "applied.csv", "policy-trace.npz")
    control_path, native_path, applied_path, trace_path = (path / name for name in names)
    for entry in (control_path, native_path, applied_path, trace_path):
        require(sha(entry) == source[f"{path.name}/{entry.name}"], "The archived original camera source changed")
    control, native, applied = (table(p) for p in (control_path, native_path, applied_path))
    with np.load(trace_path, allow_pickle=False) as trace:
        frames = trace["frames"]
        states = camera_rows(native, control, applied, trace)
    latent = []
    with torch.inference_mode():
        for i in range(0, len(frames), 96):
            field = torch.from_numpy(reconstruct(frames, i, min(i + 96, len(frames)), 1)).to(device).float() / 255
            latent.append(model.camera.policy[:-1](model.camera.spatial(field)).cpu().numpy())
    stocks = np.column_stack((states["lives"], states["bombs"])).astype(np.int64)
    shown = np.column_stack((control["spares_hud"], control["bombs_hud"])).astype(np.int64)
    return np.concatenate(latent), stocks, shown


def confusion(truth, guesses, n):
    require(np.all((truth >= 0) & (truth < n) & (guesses >= 0) & (guesses < n)), "Invalid categorical stocks")
    return np.bincount(truth * n + guesses, minlength=n*n).reshape(n, n)


def scores(matrix):
    counts = matrix.sum(1)
    return dict(confusion=matrix.tolist(), accuracy=float(np.trace(matrix) / counts.sum()),
                balanced_accuracy=float((matrix.diagonal()[counts > 0] / counts[counts > 0]).mean()))


def predict(train_x, train_y, held_x, classes):
    center, scale = train_x.mean(axis=0), np.maximum(train_x.std(axis=0), 1e-4)
    x = torch.from_numpy((train_x - center) / scale)
    y = torch.from_numpy(train_y)
    classifier = torch.nn.Linear(x.shape[1], classes)
    torch.nn.init.zeros_(classifier.weight)
    torch.nn.init.zeros_(classifier.bias)
    solver = torch.optim.LBFGS(classifier.parameters(), max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        solver.zero_grad()
        loss = torch.nn.functional.cross_entropy(classifier(x), y) + .005 * classifier.weight.square().sum()
        loss.backward()
        return loss

    solver.step(closure)
    with torch.inference_mode():
        return classifier(torch.from_numpy((held_x - center) / scale)).argmax(1).numpy()


def run(credits, release, parent, destination):
    require(sha(parent) == PARENT, "Expected the archived chronological study parent")
    torch.set_num_threads(2)
    torch.manual_seed(21749100)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actor = CameraActorCritic(CameraPolicy()).to(device).eval()
    actor.load_state_dict(torch.jit.load(str(parent), map_location="cpu").state_dict())
    members = load(release)["member_sha256"]
    data = {seed: examples(credits / f"{seed}-parent", members, actor, device) for seed in SOURCE_SEEDS}
    folds = []
    results = {key: [] for key in ("spares", "bombs")}
    for i in range(4):
        train = [k for j, k in enumerate(SOURCE_SEEDS) if j % 4 != i]
        held = list(SOURCE_SEEDS[i::4])
        folds.append(dict(train=train, held=held))
        train_x, train_y, _ = (np.concatenate(parts) for parts in zip(*(data[k] for k in train), strict=True))
        held_x, held_y, hud = (np.concatenate(parts) for parts in zip(*(data[k] for k in held), strict=True))
        for idx, label in enumerate(results):
            base_count = np.bincount(train_y[:, idx])
            predicted = predict(train_x, train_y[:, idx], held_x, 9)
            majority = np.full(len(held_y), base_count.argmax())
            results[label].append([confusion(held_y[:, idx], pred, 9) for pred in (predicted, majority, hud[:, idx])])
    metrics = {kind: {method: scores(matrix) for method, matrix in zip(
        ("playfield_linear_probe", "trained_fold_majority", "verification_only_original_hud_pixels"),
        np.sum(matrices, axis=0), strict=True)} for kind, matrices in results.items()}
    report = dict(purpose="Exploratory decoding within the archived TH07 Normal training cohort, holding out each credit from probe fitting",
                  parent_sha256=PARENT, original_release_sha256=sha(release), folds=folds,
                  frames=sum(len(row[0]) for row in data.values()), feature_columns=data[SOURCE_SEEDS[0]][0].shape[1],
                  labels="Frozen native observer at each camera clock. Original HUD column is an independent on-screen audit, available outside the playfield crop.",
                  split_scope="The parent itself played every source credit. No game or official future evaluation observations are included.",
                  metrics=metrics)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({kind: {model: [value["accuracy"], value["balanced_accuracy"]] for model, value in group.items()}
                      for kind, group in metrics.items()}))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for key in ("credits", "release", "parent", "destination"):
        args.add_argument(key, type=Path)
    configured = args.parse_args()
    run(configured.credits, configured.release, configured.parent, configured.destination)
