"""Learn when to change direction from strict native TH07 human TRAIN sequences."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.direction_switch_head import DirectionSwitchHead
from scripts.fit_th07_stage1_movement_head import encode, hidden
from scripts.th07_retail_bank import direction, training_stages
from scripts.th07_retail_fragment_intake import require, sha


SEED = 21751800
UPDATES = 600
HORIZON = 4


def stage_data(policy, source):
    ticks = source.native_tick
    movement = direction(source.replay_words[ticks[:, None] + np.arange(4)])
    prior = direction(source.replay_words[ticks[:, None] - np.arange(4, 0, -1)])
    stable = (movement == movement[:, :1]).all(1) & (prior == prior[:, :1]).all(1)
    selected = np.flatnonzero(stable)
    features, error = encode(policy, source.images[selected], "cpu")
    ticks = ticks[selected]
    actual = movement[selected, 0]
    previous = prior[selected, 0]
    consecutive = (np.diff(ticks) == 4) & (previous[1:] == actual[:-1])
    starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(consecutive, HORIZON-1).all(1))
    require(len(starts) >= 100, "A source TRAIN credit has too few exact contiguous sequences")
    with torch.inference_mode():
        last = list(policy.camera.policy.children())[-1]
        logits = last(features)[:, :9]
    return dict(author=source.author, stage=source.stage, features=features, logits=logits.clone(), ticks=ticks,
                starts=torch.from_numpy(starts), actual=torch.as_tensor(actual, dtype=torch.long),
                previous=torch.as_tensor(previous, dtype=torch.long), encoder_parity_error=error)


def matrix(head, features, logits):
    previous = torch.arange(9).expand(len(features), 9)
    return head(features.repeat_interleave(9, dim=0), logits.repeat_interleave(9, dim=0), previous.reshape(-1)).reshape(-1, 9, 9)


def fit(banks):
    torch.manual_seed(SEED)
    random = torch.Generator().manual_seed(SEED)
    model = DirectionSwitchHead(hold_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.02)
    history = []
    offsets = torch.arange(HORIZON)
    for step in range(1, UPDATES + 1):
        samples = []
        for row in banks:
            enrolled = row["starts"]
            starts = enrolled[torch.randint(len(enrolled), (12,), generator=random)]
            j = starts[:, None] + offsets
            samples.append((row["features"][j], row["logits"][j], row["actual"][j], row["previous"][j]))
        features, logits, actual, previous = (torch.cat(part) for part in zip(*samples, strict=True))
        tables = matrix(model, features.flatten(0, 1), logits.flatten(0, 1)).reshape(-1, HORIZON, 9, 9)
        index = torch.arange(len(previous))[:, None]
        conditional = -tables[index, offsets, previous, actual].mean()
        distribution = F.one_hot(previous[:, 0], 9).float()
        log_likelihood = []
        for j in range(HORIZON):
            distribution = torch.bmm(distribution[:, None], tables[:, j].exp()).squeeze(1)
            log_likelihood.append(distribution.gather(1, actual[:, j:j+1]).clamp_min(1e-9).log().mean())
        propagated = -torch.stack(log_likelihood).mean()
        loss = (conditional + propagated) / 2
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            history.append(dict(step=step, teacher_nll=float(conditional.detach()), propagated_nll=float(propagated.detach())))
    return model.eval(), history


def calibrate_hold_bias(model, banks):
    """Fit a single intercept on TRAIN authors to correct the switch prior."""
    with torch.inference_mode():
        log_odds = []
        target = []
        for row in banks:
            previous = row["previous"][:, None]
            hold = model(row["features"], row["logits"], previous[:, 0]).gather(1, previous).exp()
            log_odds.append(torch.logit(hold[:, 0], eps=1e-7))
            target.append(float((row["actual"] == row["previous"]).float().mean()))
        expected = float(np.mean(target))
        low, high = -10., 10.
        for _ in range(30):
            mid = (low + high) / 2
            actual = float(np.mean([float((logit + mid).sigmoid().mean()) for logit in log_odds]))
            if actual < expected:
                low = mid
            else:
                high = mid
        adjustment = (low + high) / 2
        model.output.bias.add_(adjustment)
    return adjustment


def dwells(actions, ticks):
    starts = np.r_[0, np.flatnonzero((np.diff(actions) != 0) | (np.diff(ticks) != 4)) + 1, len(actions)]
    return np.diff(starts)


def distance(a, b):
    knots = np.union1d(a, b)
    return float(abs(np.searchsorted(np.sort(a), knots, side="right") / len(a)
                     - np.searchsorted(np.sort(b), knots, side="right") / len(b)).max())


def measure(tables, row):
    ticks = row["ticks"]
    actual, previous = row["actual"].numpy(), row["previous"].numpy()
    stationary = previous == actual
    p = tables.numpy().astype(np.float64)
    p /= p.sum(2, keepdims=True)
    i = np.arange(len(p))
    hold = p[i, previous, previous]
    data_change = float((~stationary).mean())
    rng = np.random.default_rng(SEED)
    predicted = []
    realized_switches = []
    reset = np.r_[True, np.diff(ticks) != 4]
    for rand in rng.random((4, len(p))):
        commands = np.empty(len(p), dtype=np.int64)
        for j, table in enumerate(p):
            prior = previous[j] if reset[j] else commands[j-1]
            commands[j] = min(8, np.searchsorted(table[prior].cumsum(), rand[j], side="right"))
        predicted.append(dwells(commands, ticks))
        realized_switches.append(np.mean((np.diff(commands) != 0)[~reset[1:]]))
    choice = p[i, previous].copy()
    choice[i, previous] = 0
    target_dwell = dwells(actual, ticks)
    prediction_dwell = np.concatenate(predicted)
    return dict(rows=len(actual), expert_change_rate=data_change, teacher_change_rate=float((1-hold).mean()),
                teacher_change_brier=float(np.mean((1-hold-(~stationary))**2)), teacher_movement_nll=float(-np.log(p[i, previous, actual]).mean()),
                true_change_direction_accuracy=float((choice.argmax(1)[~stationary] == actual[~stationary]).mean()),
                sampled_change_rate=float(np.mean(realized_switches)), dwell_ks=distance(target_dwell, prediction_dwell),
                expert_median_dwell_native_ticks=float(4*np.median(target_dwell)), sampled_median_dwell_native_ticks=float(4*np.median(prediction_dwell)))


def compare(model, row):
    with torch.inference_mode():
        frozen = row["logits"].softmax(1)[:, None, :].expand(-1, 9, -1)
        challenger = matrix(model, row["features"], row["logits"]).exp()
    return dict(stage=row["stage"], parent=measure(frozen, row), persistence=measure(challenger, row))


class NativePersistence(nn.Module):
    def __init__(self, parent, head):
        super().__init__()
        self.parent = parent
        self.head = head

    def forward(self, original_camera, previous_direction):
        move, focus, shoot, bomb, value = self.parent(original_camera)
        logits = self.head(hidden(self.parent, original_camera), move, previous_direction)
        return logits, focus, shoot, bomb, value


def dump(path, doc):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def run(parent, expected_parent, banks, output, *, calibrate=False):
    require(sha(parent) == expected_parent, "The selected frozen visual base changed")
    torch.set_num_threads(2)
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    original = torch.jit.load(str(parent), map_location="cpu").eval()
    groups = []
    for study, source, expected_index in banks:
        groups.extend(stage_data(original, block) for block in training_stages(study, source, expected_index, stage_number=1, optimizer_cap=False))
    require(len(groups) >= 4 and len({row["author"].casefold() for row in groups}) == len(groups), "TRAIN-only authors duplicated or incomplete")
    report = dict(role="train", parent_sha256=expected_parent, source_index_sha256=[b[2] for b in banks],
                  design="Freeze unchanged alternative move logits, Focus, Shoot, Bomb and value. Learn one survival logit for the last selected direction and propagate on authentic four-decision sequences.",
                  updates=UPDATES, seed=SEED, group_count=len(groups), training_authors_hold_bias_calibration=calibrate,
                  unique_valid_camera_decisions=sum(len(g["actual"]) for g in groups),
                  train_sources=[dict(author=g["author"], stage=g["stage"], rows=len(g["actual"]), starts=len(g["starts"]), parity=g["encoder_parity_error"]) for g in groups])
    dump(output / "protocol.json", report)
    print(json.dumps(report), flush=True)
    model, report["fit"] = fit(groups)
    if calibrate:
        report["calibrated_hold_logit_adjustment"] = calibrate_hold_bias(model, groups)
    checks = {}
    for row in groups:
        fold = [other for other in groups if other["author"] != row["author"]]
        temporary, _ = fit(fold)
        checks[row["author"]] = compare(temporary, row)
        if calibrate:
            adjustment = calibrate_hold_bias(temporary, fold)
            checks[row["author"]]["calibrated"] = compare(temporary, row)["persistence"]
            checks[row["author"]]["calibrated_hold_logit_adjustment"] = adjustment
        print(json.dumps({row["author"]: checks[row["author"]]}), flush=True)
    report["leave_one_train_author_out"] = checks
    export = NativePersistence(original, model).eval()
    images = torch.linspace(0., 1., 9*2*112*96).reshape(9, 2, 112, 96)
    priors = torch.arange(9)
    artifact = output / "policy.ts"
    with torch.inference_mode():
        torch.jit.trace(export, (images[:1], priors[:1])).save(str(artifact))
        saved = torch.jit.load(str(artifact), map_location="cpu").eval()
        baseline, learned = original(images), saved(images, priors)
        require(all(torch.equal(a, b) for a, b in zip(baseline[1:], learned[1:], strict=True)), "Original nondirection heads changed")
        torch.testing.assert_close(learned[0].logsumexp(1), torch.zeros(9), atol=2e-6, rtol=0)
    report.update(policy_sha256=sha(artifact), runtime_seconds=time.monotonic()-started, checkpoint_scope="TRAIN diagnostic before any original trial")
    dump(output / "report.json", report)
    print(report["policy_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("parent_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank", nargs=3, action="append", required=True, metavar=("STUDY", "SOURCE", "INDEX_SHA256"))
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    run(args.parent, args.parent_sha256, [(Path(study), Path(src), digest) for study, src, digest in args.bank], args.output,
        calibrate=args.calibrate)
