"""Fit time-aware movement PPO from the original nonpersistent TH07 actor."""

import argparse
import json
from pathlib import Path
import time

import torch

from scripts.fit_th07_movement_persistence import dump
from scripts.th07_retail_fragment_intake import PARENT, require, sha
from scripts.train_th07_curriculum_ppo import crossfit
from scripts.train_th07_persistence_ppo import LocomotionUpdate, SEED, admitted_stage1, load, optimize


ARCHIVE_RECEIPT = "0dab4a1e087b3abad8ea50c71f1dae6d87b1d9f8be04367ab78ae31b1f032287"
SEEDS = tuple(seed for seed in range(21749101, 21749118) if seed != 21749104)
RATE = 2e-4


def run(parent_path, archive_receipt, credits, output):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    started = time.monotonic()
    require(sha(parent_path) == PARENT and sha(archive_receipt) == ARCHIVE_RECEIPT, "The released original TRAIN cohort or policy changed")
    base = torch.jit.load(str(parent_path), map_location="cpu").eval()
    members = load(archive_receipt)["member_sha256"]
    actor = LocomotionUpdate(base).eval()
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(role="train", parent_sha256=PARENT, archive_release_sha256=ARCHIVE_RECEIPT, seeds=list(SEEDS),
                excluded_technical_seed=21749104, learning_rate=RATE, optimizer_epochs=3, movement_kl_cap=.01,
                objective="Relearn movement timing from signed physical parent Game Starts. True native progress, spares potential and Stage2 transition reward. No generic Bomb penalty.",
                actor="The original camera encoder, Focus, Shoot and Bomb remain fixed. The hold and nine-choice residuals are initialized to preserve the original categorical probabilities.")
    dump(output / "protocol.json", plan)
    rows = []
    for seed in SEEDS:
        folder = credits / f"{seed}-parent"
        receipt = folder / "verified.json"
        for name in ("verified.json", "events.bin", "native-input.csv", "official-policy.rpy", "policy-trace.npz"):
            require(sha(folder / name) == members[f"{folder.name}/{name}"], f"Released original source changed: {folder.name}/{name}")
        row = admitted_stage1(folder, dict(seed=seed, sha256=PARENT), load(receipt), base, base, own_history=False)
        rows.append(row)
        print(json.dumps(row["audit"]), flush=True)
    x = torch.cat([row["tensors"][0] for row in rows])
    old = torch.cat([row["tensors"][3] for row in rows])
    with torch.inference_mode():
        initial, _ = actor.transition(x)
        init_parity = float((old.softmax(1) - initial.softmax(1)).abs().max())
    require(init_parity < 1e-6, "Zero timing residual failed to preserve the unmodified baseline policy")
    critics = crossfit(rows)
    updates = optimize(actor, rows, learning_rate=RATE)
    require(any(x["accepted"] for x in updates), "No valid movement PPO update within native KL ceiling")
    images = torch.linspace(0., 1., 9*2*112*96).reshape(9, 2, 112, 96)
    prior = torch.arange(9)
    artifact = output / "policy.ts"
    with torch.inference_mode():
        torch.jit.trace(actor, (images[:1], prior[:1])).save(str(artifact))
        original, fitted = base(images), torch.jit.load(str(artifact), map_location="cpu")(images, prior)
        require(all(torch.equal(a, b) for a, b in zip(original[1:4], fitted[1:4], strict=True)), "A frozen original action head changed")
    report = dict(plan, policy_sha256=sha(artifact), initial_parent_probability_max_delta=init_parity, critics=critics,
                  credit_audits=[e["audit"] for e in rows], updates=updates,
                  original_decisions=sum(len(row["reward"]) for row in rows), wall_seconds=time.monotonic()-started)
    dump(output / "report.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent_path", "archive_receipt", "credits", "output"):
        cli.add_argument(name, type=Path)
    opts = cli.parse_args()
    run(opts.parent_path, opts.archive_receipt, opts.credits, opts.output)
