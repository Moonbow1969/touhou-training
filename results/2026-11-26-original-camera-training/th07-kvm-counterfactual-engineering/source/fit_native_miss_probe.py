"""Fit and validate a frozen-camera predictor for actual next-32-tick misses."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.audit_th07_normal_letty_reach import load
from scripts.th07_hud_actor import HudActorCritic
from scripts.th07_retail_fragment_intake import PARENT, require, sha
from scripts.th08_camera_history import reconstruct


class CameraMissProbe(nn.Module):
    def __init__(self, actor, head, location, scale):
        super().__init__()
        self.camera = actor.parent.camera
        self.hud = actor.hud
        self.head = head
        self.register_buffer("location", torch.from_numpy(location))
        self.register_buffer("scale", torch.from_numpy(scale))

    def forward(self, playfield, hud_rgb):
        vision = self.camera.policy[:-1](self.camera.spatial(playfield))
        joined = torch.cat((vision, self.hud(hud_rgb)), dim=1)
        return self.head((joined - self.location) / self.scale)[:, 0].sigmoid()


def features(row, source, raw, model, device):
    trace = source / row["file"]
    physical = source / row["physical_audit"]
    actual = raw / str(row["seed"]) / "policy-trace.npz"
    rec = load(source / row["receipt"])
    require(sha(trace) == row["sha256"] and sha(physical) == row["physical_audit_sha256"]
            and sha(actual) == rec["native_source_sha256"]["policy-trace.npz"] and rec["policy_sha256"] == PARENT,
            "A registered TRAIN-only original camera was changed")
    report = load(physical)
    with np.load(trace, allow_pickle=False) as data:
        tick, spare, bomb, frame = (data[key] for key in ("native_tick", "spares", "bombs", "frames"))
    with np.load(actual, allow_pickle=False) as data:
        require(np.array_equal(data["native_tick"][:len(tick)], tick) and np.array_equal(data["frames"][:len(tick)], frame),
                "Aligned true original RGB and gray clocks differ")
        stock = data["hud_rgb"][:len(tick)]
    label = np.zeros(len(tick), dtype=bool)
    for event in report["death_events"]:
        at = event["tick"]
        label |= (tick < at) & (tick >= at - 32)
    use = (bomb > 0) & ((tick + 32 <= report["final_native_tick"]) | label)
    field = torch.from_numpy(reconstruct(frame, 0, len(tick), 1)[use])
    rgb = torch.from_numpy(stock[use])
    vectors = []
    with torch.inference_mode():
        for obs, HUD in zip(field.split(96), rgb.split(96), strict=True):
            camera = model.parent.camera
            vision = camera.policy[:-1](camera.spatial(obs.to(device).float()/255))
            vectors.append(torch.cat((vision, model.hud(HUD.to(device).float()/255)), dim=1).cpu().numpy())
    phase_ticks = [at for at in (row["original_second_nonspell_tick"], row["original_final_spell_tick"]) if at is not None]
    phase = np.searchsorted(phase_ticks, tick[use], side="right")
    age = tick[use] / 5000
    context = np.column_stack((age, age**2, spare[use], bomb[use], np.eye(3)[phase])).astype(np.float32)
    return dict(seed=row["seed"], vision=np.concatenate(vectors), context=context, target=label[use])


def fit_classifier(rows, key):
    x = np.concatenate([row[key] for row in rows])
    y = torch.from_numpy(np.concatenate([row["target"] for row in rows]).astype(np.float32))
    location, scale = x.mean(0), np.maximum(x.std(0), 1e-4)
    x = torch.from_numpy((x - location)/scale)
    policy = nn.Linear(x.shape[1], 1)
    nn.init.zeros_(policy.weight)
    nn.init.constant_(policy.bias, np.log(max(float(y.mean()), 1e-6) / max(float(1-y.mean()), 1e-6)))
    trainer = torch.optim.LBFGS(policy.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        trainer.zero_grad()
        objective = F.binary_cross_entropy_with_logits(policy(x)[:,0], y) + .002 * policy.weight.square().sum()
        objective.backward()
        return objective

    trainer.step(closure)
    return policy.eval(), location, scale


def classifier(rows, observations, key):
    policy, location, scale = fit_classifier(rows, key)
    with torch.inference_mode():
        pred = policy(torch.from_numpy((observations - location)/scale))[:,0].sigmoid().numpy()
    return pred


def scores(y, p):
    total = y.sum()
    order = np.argsort(-p)
    p, y = p[order], y[order]
    rank = np.r_[0, np.flatnonzero(np.diff(p)) + 1, len(p)]
    tps = np.r_[0, y.cumsum()][rank]
    if total == 0 or total == len(y):
        return None
    tpr = tps / total
    fpr = (rank - tps) / (len(y) - total)
    return dict(auc=float(np.dot(np.diff(fpr), (tpr[1:] + tpr[:-1]) / 2)),
                average_precision=float(np.sum(np.diff(tpr) * tps[1:] / rank[1:])),
                prevalence=float(total/len(y)))


def run(index, player, hud, study, destination, export=None):
    torch.set_num_threads(2)
    torch.manual_seed(21750320)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    registered = load(index)
    require(sha(player) == PARENT and registered["complete"] and registered["role"] == "train" and len(registered["rows"]) == 16,
            "Do not mix independent comparison games into the risk probe")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HudActorCritic(torch.jit.load(str(player))).to(device).eval()
    model.load_state_dict(torch.load(hud, map_location=device, weights_only=True))
    episodes = [features(row, index.parent, study / "raw", model, device) for row in registered["rows"]]
    generator = np.random.default_rng(21750320)
    folds = np.array_split(generator.permutation(len(episodes)), 4)
    by_seed = []
    for test in folds:
        train = [e for position, e in enumerate(episodes) if position not in test]
        held = [episodes[position] for position in test]
        sections = np.cumsum([len(row["target"]) for row in held])[:-1]
        predictions = {name: np.split(classifier(train, np.concatenate([row[name] for row in held]), name), sections)
                       for name in ("vision", "context")}
        for i, row in enumerate(held):
            by_seed.append(dict(row, **{name+"_pred": value[i] for name, value in predictions.items()}))
    labels = np.concatenate([row["target"] for row in by_seed])
    outcomes = {name: scores(labels, np.concatenate([row[name+"_pred"] for row in by_seed])) for name in ("vision", "context")}
    result = dict(train_receipts_sha256=sha(index), source_role="train", device=device, cameras=len(labels), actual_positive_cameras=int(labels.sum()),
                  risk_study="True next 32 native ticks before an observed miss, conditional on actual positive stock. Clock/phase/stock is a train-only reference.",
                  folds=[[episodes[i]["seed"] for i in group] for group in folds], held_out_credit_predictions=outcomes,
                  per_training_credit=[dict(seed=row["seed"], counts=len(row["target"]), positives=int(row["target"].sum())) for row in by_seed],
                  interpretation="Predictive probe whose out-of-fold split is within TRAIN. The source policy's Bomb actions can change the realized labels. This is not an action-effect model.")
    if export is not None:
        head, location, scale = fit_classifier(episodes, "vision")
        probe = CameraMissProbe(model.cpu(), head, location, scale).eval()
        sample = (torch.zeros(1, 2, 112, 96), torch.zeros(1, 3, 16, 64))
        with torch.inference_mode():
            torch.jit.trace(probe, sample).save(str(export))
            reloaded = torch.jit.load(str(export), map_location="cpu")
            meaningful = (torch.rand(4, 2, 112, 96), torch.rand(4, 3, 16, 64))
            torch.testing.assert_close(reloaded(*meaningful), probe(*meaningful), rtol=0, atol=0)
        result["frozen_full_train_probe"] = dict(sha256=sha(export), parent_sha256=sha(player), hud_weights_sha256=sha(hud),
            trained_on_all_source_train_credits=True, use="TRAIN anchor selection only",
            inputs="FLOAT32 normalized [current gray, absolute current-minus-previous gray] Bx2x112x96 and RGB HUD Bx3x16x64",
            output="Probability of a native miss in next 32 ticks under logged behavior. Admission was tied to positive native stock.")
    destination.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"scope": result["cameras"], "positive": result["actual_positive_cameras"], "metrics": outcomes}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("index", "player", "hud", "study", "destination"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    run(args.index, args.player, args.hud, args.study, args.destination, args.export)
