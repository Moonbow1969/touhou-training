"""Fit a matched reward-only PPO ablation using original action-aligned TH07 resources."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.fit_th07_movement_persistence import dump
from scripts.th07_resource_reward import shape_stage1_resources
from scripts.th07_retail_fragment_intake import PARENT, require, sha, table
from scripts.train_th07_curriculum_ppo import crossfit, returns
from scripts.train_th07_persistence_ppo import LocomotionUpdate, SEED, admitted_stage1, load, optimize


REGISTERED = "5f52fd9d04ee7aee54efdf55a73a1b705091b1d39efcdd5795edbc8aaa6d70d2"
ARM_NAMES = ("progress", "resources")


def load_original(study, row, parent):
    folder = study / "raw" / f"{row['seed']}-{row['arm']}"
    disposition = load(folder / "disposition.json")
    require(all(row[key] == disposition[key] for key in ("seed", "arm", "role", "sha256", "host")), "An unenrolled original was supplied")
    if disposition["status"] != "verified":
        return None, disposition["status"]
    proof_file, resources_file = folder / "verified.json", folder / "resource-decisions.csv"
    require(sha(proof_file) == disposition["verified_sha256"] and sha(resources_file) == disposition["resource_decisions_sha256"],
            "Signed original score or resource proof changed")
    proof = load(proof_file)
    resource = table(resources_file)
    with np.load(folder / "policy-trace.npz", allow_pickle=False) as trace:
        ticks, camera = trace["native_tick"], trace["camera_ns"]
    require(len(resource) == len(ticks)+1 and np.array_equal(resource["sequence"], np.arange(len(resource)))
            and np.array_equal(resource["tick"][:-1], ticks) and np.array_equal(resource["camera_ns"][:-1], camera)
            and np.all(resource["kind"][:-1] == 1) and resource["kind"][-1] in (2,3), "Original resource and policy decision boundaries disagree")
    if proof["exact_fraction"] != 1 or proof["skipped_decisions"] or proof["max_synchronous_observer_ms"] > 100:
        return None, "nonexact original control or synchronous timing"
    if not np.all(resource["valid"] == 1):
        return None, "missing native resource boundary"
    base = admitted_stage1(folder, row, proof, parent, parent, own_history=False)
    n = len(base["reward"])
    fields = resource[:n+1]
    require(np.all(fields["rank"] == 1) and np.all(fields["continues"] == 0) and np.all(fields["stage"][:-1] == 1)
            and fields["stage"][-1] == (2 if proof["stage2"] else 1), "Resource states do not describe the verified normal opening")
    enhanced, terminal = shape_stage1_resources(base["reward"], base["discounts"], points=fields["total_points"],
                       next_extend=fields["next_extend"], power=fields["power"], terminated=True)
    require(terminal == 0, "Items retained potential beyond the original objective endpoint")
    shifted = enhanced.astype(np.float32)
    audit = dict(base["audit"], same_clock_resource_rows=len(fields), maximum_resource_read_ms=1e-6*float((fields["end_ns"]-fields["begin_ns"]).max()),
                 total_point_gain=int(fields["total_points"][-1]-fields["total_points"][0]),
                 peak_power=int(fields["power"].max()), signed_resource_file_sha256=sha(resources_file))
    base["audit"] = audit
    return (base, dict(base, reward=shifted, y=returns(shifted, 0, base["discounts"]), audit=audit.copy())), None


def export(actor, parent, path):
    images = torch.linspace(0., 1., 9*2*112*96).reshape(9, 2, 112, 96)
    priors = torch.arange(9)
    with torch.inference_mode():
        torch.jit.trace(actor, (images[:1], priors[:1])).save(str(path))
        ref, new = parent(images), torch.jit.load(str(path), map_location="cpu")(images, priors)
        require(all(torch.equal(a, b) for a,b in zip(ref[1:4],new[1:4],strict=True)), "A frozen original policy head changed")


def matched_batch_gradient(actor, rows):
    features, actions, _, expected, _, _ = (torch.cat(values) for values in zip(*(row["packed"] for row in rows), strict=True))
    random = torch.Generator().manual_seed(SEED)
    minibatch = torch.randperm(len(features), generator=random)[:96]
    logits, _ = actor.transition(features[minibatch])
    logp = logits.log_softmax(1).gather(1, actions[minibatch, None])[:, 0]
    normalized = (expected-expected.mean()) / expected.std(unbiased=False).clamp_min(1e-6)
    gradient = {}
    for label, component in (("hold", actor.head), ("direction", actor.direction)):
        objective = -(logp * normalized[minibatch]).mean()
        grad = torch.autograd.grad(objective, tuple(component.parameters()), retain_graph=True)
        gradient[label] = torch.cat([piece.detach().flatten() for piece in grad])
    return gradient


def run(study, parent_path, output):
    torch.set_num_threads(2)
    protocol = study / "protocol.json"
    require(sha(protocol) == REGISTERED and sha(parent_path) == PARENT, "Unregistered original collection or parent")
    parent = torch.jit.load(str(parent_path), map_location="cpu").eval()
    collected = []
    exclusions = []
    for row in load(protocol)["lanes"]:
        source, reason = load_original(study, row, parent)
        if source is None:
            exclusions.append(dict(seed=row["seed"], reason=reason))
        else:
            collected.append(source)
            print(json.dumps(source[0]["audit"]), flush=True)
    require(len(collected) >= 4, "Fewer than four exact eligible original resource TRAIN credits")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(role="train", roster_sha256=REGISTERED, policy_sha256=PARENT, arms=list(ARM_NAMES),
                  dynamic_resource_potential="0.25*min(points / next extend, 1) + 0.15*Power/128, zero at authentic terminal",
                  matching="Exactly the same verified actor, original observations, sampled actions, value features, RNG and optimizer across both arms.",
                  credit_audits=[pair[0]["audit"] for pair in collected], excluded=exclusions)
    dump(output / "protocol.json", report)
    advantages, batch_gradients, likelihood, arms = [], [], [], {}
    for label, rows in zip(ARM_NAMES, zip(*collected, strict=True), strict=True):
        torch.manual_seed(SEED)
        actor = LocomotionUpdate(parent).eval()
        critic = crossfit(rows)
        advantages.append(torch.cat([row["packed"][3] for row in rows]).numpy())
        batch_gradients.append(matched_batch_gradient(actor, rows))
        epochs = optimize(actor, rows, learning_rate=2e-4)
        require(any(epoch["accepted"] for epoch in epochs), "A matched objective did not admit an optimizer epoch")
        policy = output / f"{label}.ts"
        export(actor, parent, policy)
        with torch.inference_mode():
            scores, _ = actor.transition(torch.cat([row["tensors"][0] for row in rows]))
            likelihood.append(scores.log_softmax(1))
        arms[label] = dict(policy_sha256=sha(policy), optimization=epochs, critic=critic)
    before, after = advantages
    baseline_rows = [pair[0] for pair in collected]
    baseline_value = torch.cat([row["packed"][4] - row["packed"][3] for row in baseline_rows]).numpy()
    mc_advantage = np.concatenate([row["y"] for row in baseline_rows]) - baseline_value
    similarities = {kind: float(F.cosine_similarity(batch_gradients[0][kind], batch_gradients[1][kind], dim=0))
                    for kind in batch_gradients[0]}
    correlation = float(np.corrcoef(before,after)[0,1])
    report.update(arms=arms, directions=dict(advantage_correlation=correlation,
                    advantage_sign_mismatch=float((np.sign(before)!=np.sign(after)).mean()),
                    advantage_difference_rmse=float(np.sqrt(np.mean((before-after)**2))),
                    initial_matched_minibatch_gradient_cosine=similarities,
                    advantage_variance={name: float(var.var()) for name,var in zip(ARM_NAMES,advantages,strict=True)},
                    correlation_with_original_mc_advantage={name: float(np.corrcoef(mc_advantage,a)[0,1])
                                                            for name,a in zip(ARM_NAMES,advantages,strict=True)},
                    near_cancelled=bool(correlation>=.95 and min(similarities.values())>=.95),
                    same_original_camera_policy_kl=float(F.kl_div(likelihood[1], likelihood[0].exp(), reduction="batchmean"))),
                  original_decisions=len(before))
    dump(output / "report.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "parent", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.study, args.parent, args.output)
