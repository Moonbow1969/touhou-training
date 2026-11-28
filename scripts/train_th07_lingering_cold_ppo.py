"""Fit time-aware PPO to verified original TH07 boss progression from Lingering Cold."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.audit_th07_normal_letty_reach import load
from scripts.th07_hud_actor import HudActorCritic
from scripts.th07_native_duration import actor_eligible, native_discount, shape_progress
from scripts.th07_retail_fragment_intake import GAME, PARENT, require, sha, slot_words, table
from scripts.th08_camera_history import reconstruct
from scripts.th08_progress_reward import GAMMA
from scripts.train_full_resolution_camera_ppo import CameraActorCritic, CameraPolicy, chosen, logits_on
from scripts.train_th07_curriculum_ppo import crossfit, returns
from scripts.train_th07_route_hud_ppo import FIELD, HUD_SHAPE, PackedPolicy, swap_diagnostic
from scripts.train_th08_normal_current_ppo import BATCH, MICROBATCH, optimize


SEED = 21750300
KL_CAP = .01
KL_TARGET = .004
RATES = (1.5e-5, 3e-5, 6e-5)
BOMB_RATE = 1.2e-4
BOMB_ENTROPY = .008
STAGE_LENGTH = 10694
PHASES = ("nonspell2_sub39", "normal_final_spell_id7")
ROSTERS = {"grayscale": tuple(range(21750301, 21750309)), "rgb": tuple(range(21750321, 21750337))}


def unpack(folder, raw, row, registration_sha, actor, device, use_hud):
    source, receipt, physical = (folder / row[key] for key in ("file", "receipt", "physical_audit"))
    require(all(sha(path) == row[key] for path, key in (
        (source, "sha256"), (receipt, "receipt_sha256"), (physical, "physical_audit_sha256"))), "A signed boss TRAIN source changed")
    audit, measures = load(receipt), load(physical)
    require(audit["seed"] == measures["seed"] == row["seed"] and audit["role"] == measures["role"] == "train"
            and audit["registration_sha256"] == row["registration_sha256"] == registration_sha
            and audit["endpoint_sha256"] == measures["source_endpoint_sha256"] == row["endpoint_sha256"]
            and audit["native_rank"] == 1 and audit["policy_sha256"] == PARENT and audit["game_sha256"] == GAME
            and audit["scenario"] == "letty-lingering-cold-2-3" and audit["first_stock"] == [2, 3]
            and measures["outcome"] == audit["outcome"] in ("game_over", "practice_stage_clear")
            and measures["physical_endpoint_verified"] and "normal_spell1_id3" in measures["independently_confirmed_phase_prefix"],
            "Expected a genuine original Lingering Cold outcome with native ID3 witness")
    with np.load(source, allow_pickle=False) as trace:
        frame, initial, action, old_lp, old_v, tick, next_tick, spare, next_spare, bomb, next_bomb = (
            trace[key] for key in ("frames", "predecessor_frame", "action", "logp", "value", "native_tick", "native_next_tick",
                                   "spares", "next_spares", "bombs", "next_bombs"))
    require(len(frame) == row["decisions"] and np.array_equal(tick[1:], next_tick[:-1])
            and np.array_equal(spare[1:], next_spare[:-1]) and np.array_equal(bomb[1:], next_bomb[:-1]),
            "A TRAIN clock or stock ledger changed")
    points = np.r_[tick, next_tick[-1]]
    live = raw / str(row["seed"])
    native_path = live / "native-input.csv"
    trace_path = live / "policy-trace.npz"
    require(sha(native_path) == audit["native_source_sha256"]["native-input.csv"]
            and sha(trace_path) == audit["native_source_sha256"]["policy-trace.npz"]
            and sha(live / "spell-phase.csv") == measures["spell_phase_sha256"], "Original phase or native key records changed")
    native = table(native_path)
    _, slots = slot_words(live, native, "practice")
    word_slots = np.asarray([slots[1].get(t, -1) for t in range(int(points[0]) + 1, int(points[-1]) + 1)], dtype=np.int64)
    if np.any(word_slots < 0):
        return None
    a = action.astype(np.int64)
    move, focus, shoot, cast = a.T
    requested = np.array([16, 0, 32])[move // 3] | np.array([64, 0, 128])[move % 3] | 4 * focus | shoot | 2 * cast
    duration = np.diff(points)
    pure = actor_eligible(requested, word_slots, duration)
    discounts = native_discount(duration, GAMMA)
    progress = 4 * (1 - discounts) / ((1 - GAMMA) * STAGE_LENGTH)
    advances = []
    phase_sources = measures["verified_playable_phase_witnesses"]
    chronological = measures["independently_confirmed_phase_prefix"]
    for phase in PHASES:
        if phase not in chronological:
            continue
        tick_witness = phase_sources[phase]["first_ordered_tick"]
        require(points[0] < tick_witness <= points[-1], "Phase event outside the genuine original exposure")
        index = int(np.searchsorted(points[1:], tick_witness, side="left"))
        progress[index] += .5 * GAMMA ** ((tick_witness - points[index] - 1) / 4)
        advances.append(dict(phase=phase, tick=tick_witness, stock=phase_sources[phase]["first_stock"]))
    clear = measures["outcome"] == "practice_stage_clear"
    potential = (np.r_[spare, next_spare[-1]] + 1).astype(float)
    if clear:
        progress[-1] += GAMMA ** ((duration[-1] - 1)/4)
    else:
        potential[-1] = 0.
    reward = shape_progress(progress, potential, discounts).astype(np.float32)
    field = reconstruct(frame, 0, len(a), 1)
    field[0, 1] = np.abs(frame[0].astype(np.int16) - initial).astype(np.uint8)
    hud = None
    if use_hud:
        with np.load(trace_path, allow_pickle=False) as raw_trace:
            require(np.array_equal(raw_trace["native_tick"][:len(a)], tick) and np.array_equal(raw_trace["frames"][:len(a)], frame),
                    "Original RGB images must align to their independently normalized action clocks")
            hud = raw_trace["hud_rgb"][:len(a)]
        require(hud.shape == (len(a), *HUD_SHAPE) and hud.dtype == np.uint8, "Invalid original HUD pixels")
    observations = torch.from_numpy(field)
    packed = observations if hud is None else torch.cat((observations.flatten(1), torch.from_numpy(hud).flatten(1)), dim=1)
    frozen = actor.actor if use_hud else actor
    camera = frozen.parent.camera if use_hud else frozen.camera
    latent = []
    with torch.inference_mode():
        for field_group in observations.split(96):
            latent.append(camera.policy[:-1](camera.spatial(field_group.to(device).float() / 255)).cpu().numpy())
        *heads, values = logits_on(actor, packed, device)
        logp = chosen(heads, torch.from_numpy(a)).numpy()
    lp_error = float(np.abs(logp - old_lp).max())
    v_error = float(np.abs(values[:, 0].numpy() - old_v.reshape(-1)).max())
    require(lp_error < 8e-4 and v_error < 3e-4, "The independent original policy did not replay")
    visual = np.concatenate(latent).astype(np.float64)
    return dict(seed=row["seed"], scene="letty_lingering_cold", boundary=None, discounts=discounts,
                active=torch.from_numpy(pure), reward=reward, y=returns(reward, 0, discounts), vision=visual,
                can_cast=torch.from_numpy(bomb > 0),
                conditioned=np.column_stack((visual, spare, bomb, tick / STAGE_LENGTH)),
                tensors=(packed, torch.from_numpy(a), torch.from_numpy(old_lp.sum(1).astype(np.float32)), torch.cat(heads, 1)),
                audit=dict(seed=row["seed"], decisions=len(a), actual_key_matched=int(pure.sum()), outcome=measures["outcome"],
                           completed_phases=len(advances) + int(clear), spells=measures["observed_original_spell_counts"],
                           verified_progress=advances, max_logp_error=lp_error, max_value_error=v_error))


def optimize_bomb(actor, packed, device, eligible):
    observations, actions, _, advantage, returns_to_go, old_logits = packed
    old_bomb = old_logits[:, -2:]
    old_logp = old_bomb.log_softmax(1).gather(1, actions[:, 3:4])[:, 0]
    # Compare exact logits using the same model batch partition before and after.
    # The archived trajectories were individually forwarded with different tail sizes.
    move, focus, shot, _, _ = logits_on(actor, observations, device)
    center, scale = advantage[eligible].mean(), advantage[eligible].std(unbiased=False).clamp(min=1e-7)
    advantage = (advantage - center) / scale
    optimizer = torch.optim.Adam(actor.parameters(), lr=BOMB_RATE, eps=1e-5)
    result = []
    for i in range(3):
        previous = {name: value.detach().clone() for name, value in actor.state_dict().items()}
        batches = torch.randperm(len(observations)).split(BATCH)
        losses = []
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            actor_count = max(1, int(eligible[batch].sum()))
            mean_loss = 0.
            for selected in batch.split(MICROBATCH):
                *_, logits, value = actor(observations[selected].to(device).float() / 255)
                logp = logits.log_softmax(1)
                choice = actions[selected, 3:4].to(device)
                admitted = eligible[selected].to(device)
                ratio = (logp.gather(1, choice)[:, 0] - old_logp[selected].to(device))[admitted].exp()
                adv = advantage[selected].to(device)[admitted]
                surrogate = torch.minimum(ratio * adv, ratio.clamp(.9, 1.1) * adv).sum()
                negative_entropy = (logp.exp() * logp)[admitted].sum()
                critic = F.smooth_l1_loss(value[:, 0], returns_to_go[selected].to(device))
                loss = (-surrogate + BOMB_ENTROPY * negative_entropy) / actor_count + .25 * critic * len(selected) / len(batch)
                loss.backward()
                mean_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(actor.parameters(), .5)
            optimizer.step()
            losses.append(mean_loss)
        *new, value = logits_on(actor, observations, device)
        for old, candidate in zip((move, focus, shot), new[:-1], strict=True):
            require(torch.equal(candidate, old), "The Bomb-only update altered an unrelated action head")
        bomb = new[-1]
        kl = float(F.kl_div(bomb.log_softmax(1)[eligible], old_bomb.softmax(1)[eligible], reduction="batchmean"))
        accepted = -1e-7 <= kl <= KL_CAP
        row = dict(epoch=i+1, joint_kl=kl, accepted=accepted, optimizer_steps=len(batches),
                   mean_loss=float(np.mean(losses)), critic_rmse=float((value[:, 0]-returns_to_go).square().mean().sqrt()),
                   parent_mean_stocked_bomb_probability=float(old_bomb.softmax(1)[eligible, 1].mean()),
                   candidate_mean_stocked_bomb_probability=float(bomb.softmax(1)[eligible, 1].mean()))
        print(json.dumps(row), flush=True)
        result.append(row)
        if not accepted:
            actor.load_state_dict(previous)
            break
    if not any(row["accepted"] for row in result):
        raise ValueError("The fixed Bomb-only update exceeded its preregistered KL cap")
    return result


def train(index, study, parent, output, warm=None, *, bomb_only=False):
    uses_hud = warm is not None
    require(not bomb_only or uses_hud, "The isolated Bomb experiment starts from the verified visible-stock initialization")
    kind = "rgb" if uses_hud else "grayscale"
    manifest = load(index)
    registration = study / "registration.json"
    registered = load(registration)
    require(manifest["complete"] and manifest["role"] == registered["role"] == "train"
            and manifest["registration_sha256"] == sha(registration) and registered["policy_sha256"] == sha(parent) == PARENT
            and tuple(sorted(row["seed"] for row in manifest["rows"])) == ROSTERS[kind], "Wait for the signed TRAIN-only roster")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = torch.jit.load(str(parent), map_location="cpu").eval()
    model = HudActorCritic(source) if uses_hud else CameraActorCritic(CameraPolicy())
    if uses_hud:
        report = load(warm / "report.json")
        require(report["parent_sha256"] == PARENT and report["validation_observed_class_gate_passed"]
                and report["checkpoint_sha256"] == sha(warm / "hud-initialized.ts"), "The learned RGB sensor did not pass its independent gate")
        model.load_state_dict(torch.load(warm / "hud-initialized.pt", map_location="cpu", weights_only=True))
        model.parent.requires_grad_(False)
        model.hud.requires_grad_(False)
        model.stock_classifier.requires_grad_(False)
    else:
        model.load_state_dict(source.state_dict())
    model.to(device).eval()
    actor = PackedPolicy(model) if uses_hud else model
    data = []
    excluded = {}
    for row in manifest["rows"]:
        if "file" not in row or row.get("outcome") not in ("game_over", "practice_stage_clear"):
            excluded[row["seed"]] = row.get("outcome", "unresolved source")
            continue
        item = unpack(index.parent, study / "raw", row, sha(registration), actor, device, uses_hud)
        if item is None:
            excluded[row["seed"]] = "missing native words"
        else:
            data.append(item)
    observed_progress = {
        (row["audit"]["completed_phases"], tuple((entry["phase"], tuple(entry["stock"]))
                                                for entry in row["audit"]["verified_progress"]))
        for row in data
    }
    require(len(data) >= (8 if uses_hud else 4) and sum(bool(row["audit"]["completed_phases"]) for row in data) >= 2
            and len(observed_progress) >= 2,
            "Require independent original phase or transition-stock variation before a boss policy update")
    diagnostics = crossfit(data)
    batch = tuple(torch.cat(parts) for parts in zip(*(row["packed"] for row in data), strict=True))
    mask = torch.cat([row["active"] & row["can_cast"] if bomb_only else row["active"] for row in data])
    require(mask.any(), "No eligible original actions remain")
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(parent_sha256=PARENT, input_mode=kind, source_receipts_sha256=sha(index), registration_sha256=sha(registration),
                    enrolled=list(ROSTERS[kind]), train_credits=[row["audit"] for row in data], excluded=excluded,
                    critic_crossfit=diagnostics, discount=GAMMA, lambda_gae=.985, seed=SEED,
                    rate_candidates=[BOMB_RATE] if bomb_only else list(RATES), joint_kl_cap=KL_CAP,
                    minimum_target_kl=None if bomb_only else KL_TARGET,
                    actor_objective="Bomb only, pure native windows with positive actual stock" if bomb_only else "All four sampled action heads",
                    bomb_entropy_coefficient=BOMB_ENTROPY if bomb_only else None,
                    phase_reward="Original Sub39 and ID7 add 0.5 each, genuine Stage Clear adds 1 with remaining-life terminal utility. Score-menu spell captures and Bomb spend receive no separate boss reward.")
    (output / "protocol.json").write_text(json.dumps(protocol, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    initial = {key: value.detach().clone() for key, value in actor.state_dict().items()}
    best = None
    attempts = []
    for rate in (BOMB_RATE,) if bomb_only else RATES:
        actor.load_state_dict(initial)
        torch.manual_seed(SEED)
        try:
            history = (optimize_bomb(actor, batch, device, mask) if bomb_only else
                       optimize(actor, batch, device, kl_cap=KL_CAP, actor_mask=mask, learning_rate=rate))
        except ValueError as exc:
            attempts.append(dict(rate=rate, rejected=str(exc)))
            print(json.dumps(attempts[-1]), flush=True)
            continue
        last = [row for row in history if row["accepted"]][-1]
        attempts.append(dict(rate=rate, epochs=history))
        if best is None or last["joint_kl"] > best[0]["joint_kl"]:
            best = last, rate, {key: value.detach().clone() for key, value in actor.state_dict().items()}, history
        if KL_TARGET <= last["joint_kl"] <= KL_CAP:
            break
    require(best is not None, "No proposed update fit the registered trust region")
    selected, rate, weights, chosen_history = best
    actor.load_state_dict(weights)
    *heads, _ = logits_on(actor, batch[0], device)
    swaps = swap_diagnostic(actor, batch[0], heads, device) if uses_hud else None
    model.cpu().eval()
    sample = batch[0][:4].float() / 255
    if uses_hud:
        flattened_field, flattened_hud = sample.split((int(np.prod(FIELD)), int(np.prod(HUD_SHAPE))), 1)
        sample = (flattened_field.reshape(-1, *FIELD), flattened_hud.reshape(-1, *HUD_SHAPE))
    else:
        sample = (sample,)
    policy = output / "policy.ts"
    with torch.inference_mode():
        torch.jit.trace(model, sample).save(str(policy))
        reloaded = torch.jit.load(str(policy), map_location="cpu")
        require(all(torch.equal(a, b) for a, b in zip(model(*sample), reloaded(*sample), strict=True)), "The boss policy changed on export")
    torch.save(model.state_dict(), output / "policy.pt")
    result = dict(policy_sha256=sha(policy), protocol_sha256=sha(output / "protocol.json"), accepted_rate=rate,
                  selected=selected, attempts=attempts, device=device, actual_train_decisions=len(mask), pure_actor_decisions=int(mask.sum()),
                  optimizer_updates=sum(row["optimizer_steps"] for row in chosen_history if row["accepted"]), stock_swapped_joint_kl=swaps)
    (output / "report.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "study", "parent", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--hud-fit", type=Path)
    parser.add_argument("--bomb-only", action="store_true")
    args = parser.parse_args()
    train(args.index, args.study, args.parent, args.output, args.hud_fit, bomb_only=args.bomb_only)
