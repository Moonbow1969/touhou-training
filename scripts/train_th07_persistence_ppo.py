"""Update the learned TH07 direction transitions from fresh verified original TRAIN credits."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.direction_switch_head import DirectionSwitchHead
from scripts.fit_th07_movement_persistence import dump
from scripts.fit_th07_stage1_movement_head import hidden
from scripts.th07_native_duration import native_discount, shape_progress
from scripts.th07_retail_fragment_intake import PARENT, require, sha, table
from scripts.th08_camera_history import reconstruct
from scripts.th08_progress_reward import GAMMA
from scripts.train_full_resolution_camera_ppo import chosen
from scripts.train_th07_curriculum_ppo import crossfit, returns


SEEDS = tuple(range(21752001, 21752007))
SEED = 21752000
STAGE_LENGTH = 10694
KL_LIMIT = .01


def load(path):
    return json.loads(path.read_bytes())


class LocomotionUpdate(nn.Module):
    def __init__(self, parent, persistence=None):
        super().__init__()
        self.parent = parent
        self.head = DirectionSwitchHead(hold_only=True)
        if persistence is not None:
            self.head.load_state_dict(persistence.head.state_dict())
        self.direction = nn.Linear(128, 9)
        self.value = nn.Linear(128, 1)
        for layer in (self.direction, self.value):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        for parameter in self.parent.parameters():
            parameter.requires_grad_(False)

    def transition(self, x):
        features, old_move, old_value, prior = x.split((128, 9, 1, 1), dim=1)
        return self.head(features, old_move + self.direction(features), prior[:, 0].long()), old_value + self.value(features)

    def forward(self, image, previous_direction):
        move, focus, shoot, bomb, value = self.parent(image)
        z = hidden(self.parent, image)
        updated_move = self.head(z, move + self.direction(z), previous_direction)
        return updated_move, focus, shoot, bomb, value + self.value(z)


def stage1_credit(root, row, persistence, parent):
    folder = root / "raw" / f"{row['seed']}-persistence"
    disposition = load(folder / "disposition.json")
    require(all(row[k] == disposition[k] for k in ("seed", "role", "arm", "sha256", "host", "action_history")),
            "A supplied source was never registered as this TRAIN policy")
    if disposition["status"] != "verified":
        return None
    receipt_path = folder / "verified.json"
    require(sha(receipt_path) == disposition["verified_sha256"], "The sealed original verifier changed")
    receipt = load(receipt_path)
    return admitted_stage1(folder, row, receipt, persistence, parent, own_history=True)


def admitted_stage1(folder, row, receipt, behavior, parent, *, own_history):
    receipt_path = folder / "verified.json"
    require(receipt["role"] == "train" and receipt["passed"] and receipt["terminal_continues"] == 0
            and receipt["seed"] == row["seed"] and receipt["sha256"] == row["sha256"]
            and receipt["skipped_decisions"] == 0 and receipt["exact_fraction"] == 1
            and receipt["score_proof"]["score_confirmed"], "A TRAIN credit is not a complete exact original")
    for name, digest in receipt["artifacts_sha256"].items():
        require(sha(folder / name) == digest, f"Original source changed: {name}")
    raw = table(folder / "native-input.csv")
    require(np.all(raw["continues"] == 0) and np.all(raw["rank"] == 1) and np.all(raw["shot"] == 0), "Original difficulty, shot or Continue mismatched")
    with np.load(folder / "policy-trace.npz", allow_pickle=False) as trace:
        frames, actions, logged, camera_ns, tick, critic = (trace[key] for key in ("frames", "action", "logp", "camera_ns", "native_tick", "value"))
    positions = np.searchsorted(raw["ns"], camera_ns, side="right") - 1
    require(np.all(positions >= 0) and np.array_equal(raw["tick"][positions], tick), "Original observed and replay clocks differ")
    first_stage = raw["stage"][positions] == 1
    n = int(first_stage.sum())
    require(n >= 2 and first_stage[:n].all() and not first_stage[n:].any(), "Stage 1 must be the opening of a real original credit")
    raw_start = raw[positions[:n]]
    require((raw_start[0]["lives"], raw_start[0]["bombs"]) == (2, 3), "Unverified opening stock")
    observation = torch.from_numpy(reconstruct(frames[:n], 0, n, 1)).float() / 255
    action = torch.from_numpy(actions[:n]).long()
    prior = torch.cat((torch.tensor([4]), action[:-1, 0]))
    packed, move_logit = [], []
    lp_error = 0.
    v_error = 0.
    with torch.inference_mode():
        for block in torch.arange(n).split(96):
            images, previous = observation[block], prior[block]
            heads = behavior(images, previous) if own_history else behavior(images)
            lp_error = max(lp_error, float((chosen(heads[:-1], action[block]) - torch.from_numpy(logged[block])).abs().max()))
            v_error = max(v_error, float((heads[-1][:, 0] - torch.from_numpy(critic[block])).abs().max()))
            move, *_, value = parent(images)
            z = hidden(parent, images)
            packed.append(torch.cat((z, move, value, previous[:, None].float()), 1))
            move_logit.append(heads[0])
    require(lp_error < 8e-4 and v_error < 3e-4, "Logged probabilities did not reproduce under own original action history")
    success = receipt["stage2"]
    stocks = receipt["stage2_resources"] if success else receipt["terminal_stock"]
    duration = np.diff(np.r_[tick[:n], receipt["stage1_native_ticks"]])
    require(np.all(duration[:-1] == 4) and 1 <= duration[-1] <= 4, "Unverified duration in exact Stage 1 stream")
    discount = native_discount(duration, GAMMA)
    native_progress = 4 * (1 - discount) / ((1 - GAMMA) * STAGE_LENGTH)
    endpoint_lives = max(0, int(stocks[0])) + 1 if success else 0
    if success:
        native_progress[-1] += 1
    potential = np.r_[raw_start["lives"] + 1, endpoint_lives]
    reward = shape_progress(native_progress, potential, discount).astype(np.float32)
    vision = torch.cat(packed)
    conditioned = np.column_stack((vision.numpy(), raw_start["lives"], raw_start["bombs"], tick[:n] / STAGE_LENGTH))
    return dict(seed=row["seed"], scene="stage1", boundary=None, discounts=discount, reward=reward, y=returns(reward, 0, discount),
                vision=vision.numpy().astype(np.float64), conditioned=conditioned, active=torch.ones(n, dtype=torch.bool),
                tensors=(vision, action[:, 0], torch.from_numpy(logged[:n, 0]).float(), torch.cat(move_logit)),
                audit=dict(seed=row["seed"], decisions=n, stage2=success, observed_stage1_native_ticks=int(receipt["stage1_native_ticks"]),
                           end_stock=stocks, stage1_original_misses=receipt["stage1_deaths"], native_logp_replay_error=lp_error,
                           native_value_replay_error=v_error, verified_receipt_sha256=sha(receipt_path), reward_sum=float(reward.sum())))


def optimize(actor, episodes, *, learning_rate=6e-5, phase_distribution=None):
    data = tuple(torch.cat(tensors) for tensors in zip(*(episode["packed"] for episode in episodes), strict=True))
    x, action, old_logp, advantage, value_target, old_move = data
    weights = None
    if phase_distribution is None:
        average = advantage.mean()
        deviation = advantage.std(unbiased=False)
    else:
        strata = [row.get("sampling_stratum", row["scene"]) for row in episodes]
        lengths = [len(row["packed"][0]) for row in episodes]
        sizes = {scene: sum(size for stratum, size in zip(strata, lengths, strict=True) if stratum == scene)
                 for scene in phase_distribution}
        require(all(sizes.values()) and abs(sum(phase_distribution.values()) - 1.) < 1e-7,
                "All requested original sampling strata must have support")
        weights = torch.cat([torch.full((size,), phase_distribution[stratum] / sizes[stratum])
                             for stratum, size in zip(strata, lengths, strict=True)])
        average = torch.dot(weights, advantage)
        deviation = torch.dot(weights, (advantage - average).square()).sqrt()
    advantage = (advantage - average) / deviation.clamp(min=1e-6)
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW((p for p in actor.parameters() if p.requires_grad), lr=learning_rate, weight_decay=.01)
    history = []
    for epoch in range(3):
        previous = {name: param.detach().clone() for name, param in actor.state_dict().items()}
        indices = (torch.randperm(len(x), generator=rng) if weights is None else
                   torch.multinomial(weights, len(x), replacement=True, generator=rng))
        batches = indices.split(96)
        terms = []
        for j in batches:
            logit, value = actor.transition(x[j])
            logp = logit.log_softmax(1)
            ratio = (logp.gather(1, action[j, None])[:, 0] - old_logp[j]).exp()
            a = advantage[j]
            surrogate = torch.minimum(ratio * a, ratio.clamp(.9, 1.1) * a).mean()
            value_loss = F.smooth_l1_loss(value[:, 0], value_target[j])
            entropy = -(logp.exp()*logp).sum(1).mean()
            anchor = F.kl_div(logp, old_move[j].softmax(1), reduction="batchmean")
            loss = -surrogate + .25 * value_loss - .001 * entropy + .05 * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), .5)
            optimizer.step()
            terms.append(float(loss.detach()))
        with torch.inference_mode():
            new, value = actor.transition(x)
            divergence = F.kl_div(new.log_softmax(1), old_move.softmax(1), reduction="none").sum(1)
            kl = float(divergence.mean() if weights is None else torch.dot(weights, divergence))
        accepted = -1e-7 <= kl <= KL_LIMIT
        history.append(dict(epoch=epoch+1, accepted=accepted, updates=len(batches), kl=kl,
                            mean_loss=float(np.mean(terms)), critic_rmse=float((value[:, 0]-value_target).square().mean().sqrt())))
        if weights is not None:
            counts = torch.bincount(indices, minlength=len(x)).split(lengths)
            history[-1]["presentations"] = {
                scene: sum(int(count.sum()) for stratum, count in zip(strata, counts, strict=True) if stratum == scene)
                for scene in phase_distribution
            }
        print(json.dumps(history[-1]), flush=True)
        if not accepted:
            actor.load_state_dict(previous)
            break
    return history


def run(root, parent_path, policy_path, output):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    source = root / "protocol.json"
    plan = load(source)
    require(plan["role"] == "train" and tuple(row["seed"] for row in plan["lanes"]) == SEEDS
            and sha(parent_path) == PARENT and sha(policy_path) == plan["policy_sha256"], "Unexpected native training roster or policy")
    parent = torch.jit.load(str(parent_path), map_location="cpu").eval()
    behavior = torch.jit.load(str(policy_path), map_location="cpu").eval()
    records = [stage1_credit(root, row, behavior, parent) for row in plan["lanes"]]
    episodes = [e for e in records if e is not None]
    require(len(episodes) >= 4, "The roster did not produce four fully verifiable original credits")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(role="train", registration_sha256=sha(source), parent=sha(parent_path), behavior=sha(policy_path),
                  initial_observation="Original grayscale/current difference and the actor's preceding sampled direction",
                  reward="Verified Stage 1 native progress with a one-point Stage 2 entry reward, potential from remaining lives, no Bomb-spend term",
                  variant="Train hold and direction residual on true four-native-tick conditional transitions. The three nondirection action heads are frozen.",
                  credit_audits=[e["audit"] for e in episodes], excluded=[row["seed"] for row,e in zip(plan["lanes"], records, strict=True) if e is None],
                  gamma_native_four_ticks=GAMMA, learning_rate=6e-5, kl_ceiling=KL_LIMIT, seed=SEED)
    dump(output / "protocol.json", report)
    report["critics"] = crossfit(episodes)
    actor = LocomotionUpdate(parent, behavior).eval()
    report["optimization"] = optimize(actor, episodes)
    require(any(epoch["accepted"] for epoch in report["optimization"]), "No optimizer epoch satisfied the recorded movement KL ceiling")
    pixels = torch.linspace(0., 1., 9*2*112*96).reshape(9, 2, 112, 96)
    prior = torch.arange(9)
    released = output / "policy.ts"
    with torch.inference_mode():
        torch.jit.trace(actor, (pixels[:1], prior[:1])).save(str(released))
        scripted = torch.jit.load(str(released), map_location="cpu").eval()
        reference, changed = behavior(pixels, prior), scripted(pixels, prior)
        require(all(torch.equal(a, b) for a, b in zip(reference[1:4], changed[1:4], strict=True)), "Nonmovements have changed")
        require(not torch.equal(reference[0], changed[0]), "No learned movement update survived export")
    report.update(policy_sha256=sha(released), actual_train_decisions=sum(len(row["reward"]) for row in episodes),
                  learner_seconds=time.monotonic()-started)
    dump(output / "report.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "behavior", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.root, args.parent, args.behavior, args.output)
