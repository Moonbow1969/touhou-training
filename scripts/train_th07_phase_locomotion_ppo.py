"""Fit a movement-only actor on phase-balanced, original TH07 TRAIN credits."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.fit_th07_movement_persistence import dump
from scripts.score_th07_letty_full_horizon import PHASE_ORDER
from scripts.th07_native_duration import native_discount, shape_progress
from scripts.th07_retail_fragment_intake import GAME, PARENT, require, sha
from scripts.th08_camera_history import frame_pair, reconstruct
from scripts.th08_progress_reward import GAMMA
from scripts.train_full_resolution_camera_ppo import CameraActorCritic, CameraPolicy, chosen
from scripts.train_th07_curriculum_ppo import crossfit, returns
from scripts.train_th07_lingering_cold_ppo import unpack
from scripts.train_th07_persistence_ppo import LocomotionUpdate, optimize


SEED = 21753000
STAGE_TICKS = 10694
MIX = {"ordinary": .25, "full_letty": .50, "lingering_cold": .25}
SAMPLING = {"ordinary": .25, "letty_low_stock": .30, "letty_full_stock": .20, "lingering_cold": .25}
RATES = (.0002, .0004, .0008, .0016)
KL_TARGET = .004
LEGACY = "fdc17e88e3cab81219c249cdad8bd9d07325d0bd0aac859a0f5202e7a7e37c40"
MOMENTUM = "765652769eb93185988e0611900e4585d46150d436fdb7cfc3ac1263e7964f9f"
GAMER = "7e9b2cd15742d4c29426e7553aad3cbd53a324423838df45ffc50b1566fcc59c"
GAMER_INTAKE = "6ce5624fde050b362215f5570d7f239f86f8781921837cb570530fd36879ae9c"
LATE = (
    ("letty-lingering-cold-train", "b12cef045c7fef82b9fbe860444749e8836cbc0074b008f7d05f96f33cf97265",
     "2ebf4d790d8925223dbaef0863ca996afc1accc605e5cffdb708e68608f031ea"),
    ("letty-lingering-cold-rgb-train", "beee004188e1a8818dcc298f9c8088b125fdc2a9008e4275c88c88135bfe22b5",
     "4e4ae5fc2fd8611a8f2acbd008b7bb725936a6fd9aac3bbb4810fa1f9b251ec3"),
)


def read(path):
    return json.loads(path.read_bytes())


def forward(actor, frames, device):
    with torch.inference_mode():
        features = torch.cat([actor.camera.policy[:-1](actor.camera.spatial(block.to(device).float() / 255))
                              for block in torch.from_numpy(frames).split(96)])
        heads = actor.camera.policy[-1](features).split((9, 2, 2, 2), dim=1)
        values = actor.value(features)[:, 0]
    return features.cpu().clone(), tuple(x.cpu().clone() for x in heads), values.cpu().clone()


def phase_features(vision, stock_time, scene):
    bits = np.eye(len(MIX))[tuple(MIX).index(scene)]
    return np.column_stack((vision, stock_time, np.tile(bits, (len(vision), 1))))


def retime(path, receipt, scene, actor, device, witnesses=None):
    require(receipt["role"] == "train" and receipt["qualified"] and receipt["continues"] == 0
            and receipt["native_rank"] == 1 and receipt["game_sha256"] == GAME
            and receipt["policy_sha256"] == PARENT and sha(path) == receipt["sha256"],
            "An ineligible or changed original TRAIN source was supplied")
    practice = scene == "full_letty"
    require(receipt["source_kind"] == ("practice" if practice else "game_start"), "Wrong original entry point")
    outcome = receipt["outcome"]
    success = outcome in ("practice_stage_clear", "stage2_entry")
    timeout = outcome == "native_tick_cutoff"
    require(outcome in (("game_over", "practice_stage_clear", "native_tick_cutoff") if practice else ("game_over", "stage2_entry")),
            "Unexpected original end condition")
    with np.load(path, allow_pickle=False) as source:
        pixels, predecessor, raw_action, logged, logged_value, eligible, duration, terminal = (
            source[k] for k in ("frames", "predecessor_frame", "action", "logp", "value", "native_action_eligible",
                                "native_ticks_under_command", "terminated"))
        clocks = [(source[k], source[n]) for k,n in (("native_stage", "native_next_stage"),
                  ("native_tick", "native_next_tick"), ("spares", "next_spares"), ("bombs", "next_bombs"))]
        next_frame, next_value = source["boundary_frame"], float(source["boundary_value"])
    size = len(pixels)
    require(size >= 2 and size == receipt["decisions"] and len(raw_action) == size
            and eligible.shape == duration.shape == terminal.shape == (size,) and eligible.dtype == np.bool_
            and not terminal[:-1].any() and bool(terminal[-1]) == (outcome in ("game_over", "practice_stage_clear"))
            and all(a.shape == b.shape == (size,) and np.array_equal(a[1:], b[:-1]) for a,b in clocks),
            "Original decisions, times, stock or terminal flags do not align")
    (stage, next_stage), (tick, next_tick), (spare, next_spare), (bomb, next_bomb) = clocks
    require((stage == 1).all() and ((next_stage[-1] == 2) == (outcome == "stage2_entry"))
            and np.array_equal(duration[:-1], np.diff(tick)) and int(duration.sum()) == receipt["native_elapsed_ticks"],
            "Original Stage 1 timing or outcome mismatch")
    original = reconstruct(pixels, 0, size, 1)
    original[0] = frame_pair(pixels[0], predecessor)
    vision, heads, value = forward(actor, original, device)
    action = torch.from_numpy(raw_action.astype(np.int64))
    lp_error = float((chosen(heads, action) - torch.from_numpy(logged)).abs().max())
    value_error = float((value - torch.from_numpy(logged_value.reshape(-1))).abs().max())
    require(lp_error < 8e-4 and value_error < 3e-4, "The frozen original policy was not reproduced")
    discount = native_discount(duration, GAMMA)
    progress = 4 * (1 - discount) / ((1 - GAMMA) * STAGE_TICKS)
    advancements = []
    if witnesses:
        for phase in PHASE_ORDER[1:]:
            if phase not in witnesses:
                continue
            event = witnesses[phase]["first_ordered_tick"]
            require(tick[0] < event <= next_tick[-1], "A physical phase event falls outside the TRAIN credit")
            slot = np.searchsorted(next_tick, event, side="left")
            progress[slot] += .5 * GAMMA ** ((event - tick[slot] - 1) / 4)
            advancements.append(phase)
    potential = np.r_[spare + 1, 0.].astype(float)
    if success:
        progress[-1] += GAMMA ** ((int(duration[-1]) - 1) / 4)
        potential[-1] = next_spare[-1] + 1
    boundary, bootstrap = None, 0.
    if timeout:
        last, _, boundary_value = forward(actor, frame_pair(next_frame, pixels[-1])[None], device)
        bootstrap = float(boundary_value.item())
        require(abs(bootstrap - next_value) < 3e-4, "Authenticated playable cutoff value mismatch")
        potential[-1] = next_spare[-1] + 1
        final = last.numpy().astype(float)
        boundary = dict(vision=final, conditioned=phase_features(final, [[next_spare[-1], next_bomb[-1], next_tick[-1] / STAGE_TICKS]], scene))
    reward = shape_progress(progress, potential, discount).astype(np.float32)
    visual = vision.numpy().astype(float)
    return dict(seed=receipt["seed"], scene=scene, boundary=boundary, discounts=discount, active=torch.from_numpy(eligible),
                vision=visual, conditioned=phase_features(visual, np.column_stack((spare, bomb, tick / STAGE_TICKS)), scene),
                reward=reward, y=returns(reward, bootstrap, discount), actions=action, movement=heads[0], archived_value=value,
                audit=dict(seed=receipt["seed"], scene=scene, decisions=size, exact=int(eligible.sum()),
                           outcome=outcome, first_stock=receipt["first_stock"], native_ticks=int(duration.sum()),
                           verified_phase_advancements=advancements, max_logp_error=lp_error, max_value_error=value_error,
                           source_sha256=receipt["sha256"], endpoint_sha256=receipt["endpoint_sha256"]))


def legacy_sources(study, actor, device):
    ledger = study / "th07-retail-curriculum-ppo" / "manifest.json"
    require(sha(ledger) == LEGACY, "The legacy TRAIN roster changed")
    manifest = read(ledger)
    for row in manifest["rows"]:
        if row["scene"] not in ("normal", "letty_full", "letty_low"):
            continue
        receipt_path = ledger.parent / row["receipt"]
        require(row["role"] == "train" and row["seed"] not in manifest["held_seeds"]
                and sha(receipt_path) == row["receipt_sha256"], "The legacy source was not signed for TRAIN")
        receipt = read(receipt_path)
        require(row["sha256"] == receipt["sha256"] and row["seed"] == receipt["seed"], "Legacy credit identity mismatch")
        yield retime(ledger.parent / row["file"], receipt, "ordinary" if row["scene"] == "normal" else "full_letty", actor, device)


def late_sources(study, intake, actor, device):
    for name, source_sha, registration_sha in LATE:
        folder = intake / name
        originals = study / ("th07-" + name)
        ledger = folder / "intake-index.json"
        require(sha(ledger) == source_sha and sha(originals / "registration.json") == registration_sha,
                "Independent spell TRAIN roster changed")
        signed = read(ledger)
        require(signed["complete"] and signed["role"] == "train" and signed["registration_sha256"] == registration_sha,
                "Unsealed spell TRAIN roster")
        for row in signed["rows"]:
            episode = unpack(folder, originals / "raw", row, registration_sha, actor, device, False)
            require(episode is not None, "Lost original Lingering Cold native key words")
            _, action, _, logits = episode.pop("tensors")
            scene = "lingering_cold"
            with torch.inference_mode():
                archived_value = actor.value(torch.from_numpy(episode["vision"].astype(np.float32)).to(device))[:, 0].cpu().clone()
            episode["conditioned"] = phase_features(episode["vision"], episode["conditioned"][:, -3:], scene)
            episode.update(scene=scene, actions=action, movement=logits[:, :9], archived_value=archived_value)
            episode["audit"].update(scene=scene, source_sha256=row["sha256"], endpoint_sha256=row["endpoint_sha256"])
            yield episode


def pack(episode):
    move = episode.pop("movement")
    action = episode.pop("actions")[:, 0]
    previous = torch.cat((torch.tensor([4]), action[:-1]))
    inherited_exact = torch.cat((torch.ones(1, dtype=torch.bool), episode["active"][:-1]))
    value = episode.pop("archived_value")
    encoded = torch.cat((torch.from_numpy(episode["vision"].astype(np.float32)), move, value[:, None], previous[:, None].float()), dim=1)
    logged = move.log_softmax(1).gather(1, action[:, None])[:, 0]
    episode["active"] &= inherited_exact
    episode["tensors"] = (encoded, action, logged, move)
    episode["audit"]["actor_windows_including_exact_preceding_action"] = int(episode["active"].sum())
    return episode


def fresh_sources(study, actor, device):
    momentum = study / "th07-full-letty-phase-train"
    require(sha(momentum / "registration.json") == MOMENTUM, "Changed Momentum TRAIN registration")
    summary = read(momentum / "result.json")
    require(summary["registration_sha256"] == MOMENTUM and summary["attempted"] == 4, "Incomplete Momentum roster")
    for seed in range(21752801, 21752805):
        physical = read(momentum / f"original-{seed}.json")
        if not physical["qualified"]:
            continue
        receipt = read(momentum / "normalized" / f"{seed}.json")
        require(receipt["registration_sha256"] == physical["registration_sha256"] == MOMENTUM
                and receipt["seed"] == physical["seed"] == seed and physical["role"] == "train"
                and physical["physical"]["source_endpoint_sha256"] == receipt["endpoint_sha256"]
                and physical["timeline"]["independently_confirmed_phase_prefix"][:1] == [PHASE_ORDER[0]],
                "The original Momentum roster, phase or identity changed")
        yield retime(momentum / "normalized" / f"{seed}.npz", receipt, "full_letty", actor, device,
                     physical["timeline"]["verified_playable_phase_witnesses"])

    gamer = study / "th07-letty-phase-stock-train"
    require(sha(gamer / "registration.json") == GAMER, "Changed Gamer TRAIN registration")
    index = gamer / "independent-intake" / "optimizer-manifest.json"
    require(sha(index) == GAMER_INTAKE, "Changed independent Gamer TRAIN admission")
    manifest = read(index)
    require(manifest["role"] == "train" and manifest["mode"] == "full-letty-stock"
            and manifest["policy_sha256"] == PARENT and manifest["registration_sha256"] == GAMER
            and manifest["registered_seeds"] == list(range(21752901, 21752909)), "Unexpected Gamer TRAIN manifest")
    for row in manifest["rows"]:
        receipt_path = index.parent / row["receipt"]
        require(row["role"] == "train" and row["seed"] in manifest["registered_seeds"] and row["qualified"]
                and row["physical_endpoint_verified"] and row["registration_sha256"] == GAMER
                and row["independently_confirmed_phase_prefix"][:1] == [PHASE_ORDER[0]]
                and sha(receipt_path) == row["receipt_sha256"]
                and sha(index.parent / row["physical_audit"]) == row["verify_sha256"], "Unsigned Gamer TRAIN credit")
        receipt = read(receipt_path)
        require(receipt["seed"] == row["seed"] and receipt["sha256"] == row["sha256"]
                and receipt["endpoint_sha256"] == row["original_endpoint_sha256"]
                and receipt["first_stock"] == [row["initial_spares"], row["initial_bombs"]]
                and receipt["outcome"] == row["outcome"], "The certified Gamer original changed")
        witnesses = {phase: row["original_phase_witnesses"][phase] for phase in row["independently_confirmed_phase_prefix"]}
        yield retime(index.parent / row["file"], receipt, "full_letty", actor, device, witnesses)


def save_cache(args, actor, device):
    episodes = []
    for stream in (legacy_sources(args.study, actor, device), late_sources(args.study, args.intake, actor, device)):
        for episode in stream:
            episodes.append(pack(episode))
            print(json.dumps(episodes[-1]["audit"]), flush=True)
    pending = args.cache.with_suffix(".partial")
    with pending.open("wb") as stream:
        torch.save(dict(parent=PARENT, sources=[LEGACY, *[x[1] for x in LATE]], episodes=episodes), stream)
    pending.replace(args.cache)


def fit(episodes, parent, output):
    require(len(episodes) == len({e["seed"] for e in episodes}), "Repeated original episodes in training")
    output.mkdir(parents=True, exist_ok=False)
    critic = crossfit(episodes)
    for episode in episodes:
        episode["packed"] = tuple(x[episode["active"]] for x in episode["packed"])
        scene = episode["scene"]
        if scene == "full_letty":
            scene = "letty_low_stock" if episode["audit"]["first_stock"][0] == 0 else "letty_full_stock"
        episode["sampling_stratum"] = scene
    report = dict(parent=PARENT, original_roles="train", mix=MIX, sampling_strata=SAMPLING, rates=RATES, target_kl=KL_TARGET, critics=critic,
                  credits=[e["audit"] for e in episodes], attempts=[])
    report["unique_original_eligible"] = {scene: sum(len(e["packed"][0]) for e in episodes if e["scene"] == scene) for scene in MIX}
    report["unique_original_eligible_by_sampling_stratum"] = {
        scene: sum(len(e["packed"][0]) for e in episodes if e["sampling_stratum"] == scene) for scene in SAMPLING}
    require(all(report["unique_original_eligible"].values()), "Missing TRAIN phase support")
    selected, best = None, -1.
    for rate in RATES:
        actor = LocomotionUpdate(parent).eval()
        steps = optimize(actor, episodes, learning_rate=rate, phase_distribution=SAMPLING)
        accepted = [x for x in steps if x["accepted"]]
        report["attempts"].append(dict(rate=rate, epochs=steps))
        if accepted and accepted[-1]["kl"] > best:
            selected, best = actor, accepted[-1]["kl"]
            report["chosen_learning_rate"] = rate
        if best >= KL_TARGET:
            break
    require(selected is not None, "All original movement updates exceeded the trust ceiling")
    pixels = torch.linspace(0., 1., 9 * 2 * 112 * 96).reshape(9, 2, 112, 96)
    prior = torch.arange(9)
    path = output / "policy.ts"
    with torch.inference_mode():
        torch.jit.trace(selected, (pixels[:1], prior[:1])).save(str(path))
        scripted = torch.jit.load(str(path)).eval()
        reference, changed = parent(pixels), scripted(pixels, prior)
        require(all(torch.equal(x, y) for x,y in zip(reference[1:4], changed[1:4], strict=True))
                and not torch.equal(reference[0], changed[0]), "Export changed a frozen action head or failed to change movement")
    report.update(movement_kl=best, hit_target_kl=best >= KL_TARGET, policy_sha256=sha(path), batch_size=96,
                  reward="Discounted native progress, authentic phase crossings and objective completion, spare-life potential, no Bomb cost")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "study", "intake", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--with-fresh", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    require(sha(args.parent) == PARENT, "Wrong original frozen behavior policy")
    parent = torch.jit.load(str(args.parent), map_location="cpu").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actor = CameraActorCritic(CameraPolicy()).eval()
    actor.load_state_dict(parent.state_dict())
    actor.to(device)
    if not args.cache.exists():
        save_cache(args, actor, device)
    if args.out:
        cache_sha = sha(args.cache)
        cache = torch.load(args.cache, map_location="cpu", weights_only=False)
        require(cache["parent"] == PARENT and cache["sources"] == [LEGACY, *[x[1] for x in LATE]], "Feature cache points at different originals")
        start = time.monotonic()
        if args.with_fresh:
            for episode in fresh_sources(args.study, actor, device):
                cache["episodes"].append(pack(episode))
                print(json.dumps(episode["audit"]), flush=True)
        report = fit(cache["episodes"], parent, args.out)
        report.update(cache_sha256=cache_sha, learner_seconds=time.monotonic() - start,
                      signed_train_rosters=cache["sources"] + ([MOMENTUM, GAMER, GAMER_INTAKE] if args.with_fresh else []))
        dump(args.out / "report.json", report)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
