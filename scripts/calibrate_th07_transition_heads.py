"""Fit three direction transition intercepts from disjoint original TRAIN sources."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_movement_persistence import dump
from scripts.th07_retail_bank import direction, training_stages
from scripts.th07_retail_fragment_intake import require, sha, table
from scripts.th08_camera_history import reconstruct
from scripts.train_th07_persistence_ppo import SEEDS, load


EARLY_START, EARLY_END = 16, 1999
NEUTRAL = 4
HUMAN_INDEX = "3178f7e13d71e636d01a9a3352bbf50a04bbb39d92231826977a16cc3fd754c3"


def transition_index(previous):
    wanted = torch.arange(9, device=previous.device)[None, :]
    before = previous[:, None]
    changes = wanted != before
    transition = torch.where(before == NEUTRAL, 1, torch.where(wanted == NEUTRAL, 3, 2))
    return torch.where(changes, transition, 0)


def category_probabilities(logits, previous):
    grouping = F.one_hot(transition_index(previous), 4).type_as(logits)
    return (logits.softmax(1)[:, :, None] * grouping).sum(1)


class CalibratedTransitions(nn.Module):
    def __init__(self, original, offsets):
        super().__init__()
        self.original = original
        self.register_buffer("offsets", torch.cat((torch.zeros(1), offsets.detach())))

    def forward(self, observation, previous):
        move, focus, shoot, bomb, value = self.original(observation, previous)
        return move + self.offsets[transition_index(previous)], focus, shoot, bomb, value


def human_target(study, source):
    counts = []
    for row in training_stages(study, source, HUMAN_INDEX, stage_number=1, optimizer_cap=False):
        clock = np.arange(EARLY_START, min(EARLY_END, len(row.replay_words)), 4)
        actual = direction(row.replay_words[clock])
        before = torch.from_numpy(direction(row.replay_words[clock-4])).long()
        groups = transition_index(before).gather(1, torch.from_numpy(actual).long()[:, None])[:, 0]
        by_prior = torch.stack([groups[before == NEUTRAL].bincount(minlength=4), groups[before != NEUTRAL].bincount(minlength=4)])
        probabilities = by_prior.float() / by_prior.sum(1, keepdim=True)
        counts.append(dict(author=row.author, moves=len(actual), transition_counts=by_prior.tolist(), rates=probabilities.tolist()))
    require(len(counts) == 4, "A signed TRAIN author is missing")
    return torch.tensor([x["rates"] for x in counts]).mean(0), counts


def extract_actor_policies(study, policy, actor):
    signed = load(study / "protocol.json")
    require(signed["role"] == "train" and signed["policy_sha256"] == sha(policy)
            and tuple(row["seed"] for row in signed["lanes"]) == SEEDS, "Original calibration credits changed allocation")
    records = []
    for row in signed["lanes"]:
        folder = study / "raw" / f"{row['seed']}-persistence"
        raw, verifier = folder / "disposition.json", folder / "verified.json"
        sealed, proof = load(raw), load(verifier)
        require(sealed["status"] == "verified" and sha(verifier) == sealed["verified_sha256"] and proof["role"] == "train"
                and proof["seed"] == row["seed"] and proof["sha256"] == sha(policy) and proof["terminal_continues"] == 0
                and proof["exact_fraction"] == 1 and proof["skipped_decisions"] == 0, "Expected exact native TRAIN-only source")
        for key in ("native-input.csv", "policy-trace.npz"):
            require(sha(folder / key) == proof["artifacts_sha256"][key], "Original signed camera or native input changed")
        native = table(folder / "native-input.csv")
        with np.load(folder / "policy-trace.npz", allow_pickle=False) as raw_trace:
            frames, action, clock, timestamp = (raw_trace[key] for key in ("frames", "action", "native_tick", "camera_ns"))
        at = np.searchsorted(native["ns"], timestamp, side="right") - 1
        selected = np.flatnonzero((native["stage"][at] == 1) & (clock >= EARLY_START) & (clock <= EARLY_END))
        require(len(selected) == 496 and np.all(np.diff(selected) == 1) and np.all(np.diff(clock[selected]) == 4),
                "The fixed early original TRAIN exposure isn't complete")
        x = torch.from_numpy(reconstruct(frames, 0, int(selected[-1])+1, 1)[selected]).float()/255
        before = torch.from_numpy(action[selected-1, 0]).long()
        require(np.array_equal(before.numpy(), direction(native["word"][at[selected]])), "Original retained previous directions disagree")
        with torch.inference_mode():
            y = torch.cat([actor(obs, prior)[0] for obs, prior in zip(x.split(96), before.split(96), strict=True)])
        records.append(dict(seed=proof["seed"], logits=y, before=before, receipt_sha256=sha(verifier)))
    return records


def mean_transition_rates(logits, before):
    table = category_probabilities(logits, before)
    return torch.stack([table[before == NEUTRAL].mean(0), table[before != NEUTRAL].mean(0)])


def fit(records, target):
    offsets = nn.Parameter(torch.zeros(3))
    trainer = torch.optim.LBFGS([offsets], lr=1., max_iter=100, line_search_fn="strong_wolfe")
    logits = torch.cat([row["logits"] for row in records]).clone().detach()
    previous = torch.cat([row["before"] for row in records])
    groups = transition_index(previous)

    def model_rates():
        change = torch.cat((torch.zeros(1), offsets))
        return mean_transition_rates(logits + change[groups], previous)

    def loss():
        trainer.zero_grad()
        predicted = model_rates()
        objective = -(target * predicted.clamp_min(1e-12).log()).sum() + .0001 * offsets.square().sum()
        objective.backward()
        return objective

    trainer.step(loss)
    with torch.no_grad():
        return offsets.detach(), mean_transition_rates(logits, previous).tolist(), model_rates().tolist()


def run(original, human, replay, native, output):
    torch.set_num_threads(2)
    parent = torch.jit.load(str(original), map_location="cpu").eval()
    target, experts = human_target(human, replay)
    originals = extract_actor_policies(native, original, parent)
    output.mkdir(parents=True, exist_ok=False)
    offset, initial, achieved = fit(originals, target)
    actor = CalibratedTransitions(parent, offset).eval()
    images = torch.linspace(0, 1, 9*2*112*96).reshape(9, 2, 112, 96)
    previous = torch.arange(9)
    filename = output / "policy.ts"
    with torch.inference_mode():
        torch.jit.trace(actor, (images[:1], previous[:1])).save(str(filename))
        exported = torch.jit.load(str(filename), map_location="cpu")
        frozen, updated = parent(images, previous), exported(images, previous)
        require(all(torch.equal(a, b) for a, b in zip(frozen[1:], updated[1:], strict=True)), "Nondirection heads changed")
    record = dict(role="train", original_policy_sha256=sha(original), policy_sha256=sha(filename),
                  human_corpus_sha256=HUMAN_INDEX, native_train_sha256=sha(native / "protocol.json"),
                  early_native_ticks=[EARLY_START, EARLY_END], authors=experts,
                  originals=[dict(seed=row["seed"], receipt_sha256=row["receipt_sha256"], decisions=len(row["before"])) for row in originals],
                  columns=["stay", "neutral_to_move", "move_to_other_move", "move_to_neutral"], prior_rows=["neutral", "move"],
                  three_logit_offsets=offset.tolist(), mean_real_human_target=target.tolist(), same_native_cameras_before=initial,
                  same_native_cameras_after=achieved, method="Match the expert transition frequencies on fixed camera histories from the six fresh old-policy TRAIN credits. All original model weights are frozen. No held source was loaded.")
    dump(output / "report.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "human", "replay", "native", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.original, args.human, args.replay, args.native, args.output)
