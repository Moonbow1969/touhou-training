"""Fit a bounded original TH07 Normal route PPO pilot from signed handoffs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.admit_th07_route_train import PURPOSE, SEED_RANGES
from scripts.audit_th07_normal_letty_reach import load
from scripts.th07_hud_actor import HUD_SHAPE, HudActorCritic
from scripts.th07_native_duration import native_discount, shape_progress
from scripts.th07_retail_fragment_intake import PARENT, require, sha
from scripts.th08_camera_history import reconstruct
from scripts.th08_progress_reward import GAMMA
from scripts.train_full_resolution_camera_ppo import chosen, logits_on
from scripts.train_th07_curriculum_ppo import crossfit, returns
from scripts.train_th08_normal_current_ppo import optimize


SEED = 21750200
FIELD = (2, 112, 96)
BOMB_VALUE = .2
FIRST_ORDINARY_WAVE = 60
STAGE_LENGTH = 10694
KL_CAP = .01


class PackedPolicy(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, pixels):
        field, hud = pixels.split((int(np.prod(FIELD)), int(np.prod(HUD_SHAPE))), dim=1)
        return self.actor(field.reshape(-1, *FIELD), hud.reshape(-1, *HUD_SHAPE))


def load_credit(folder, row, actor, device, *, prewave_cost=False):
    path = folder / row["path"]
    require(sha(path) == row["sha256"], "Sealed route data changed")
    with np.load(path, allow_pickle=False) as data:
        frame, hud, action, behavior, behavior_v = (data[name] for name in ("frames", "hud_rgb", "action", "logp", "value"))
        ticks, spares, bombs, valid = (data[name] for name in ("native_tick", "state_spares", "state_bombs", "actor_mask"))
    n = len(action)
    require(n == row["decisions"] and frame.shape == (n, 112, 96) and hud.shape == (n, *HUD_SHAPE)
            and valid.shape == (n,) and valid.dtype == np.bool_ and int(valid.sum()) == row["actual_key_matched_decisions"]
            and all(len(x) == n + 1 for x in (spares, bombs, ticks)) and np.all(spares >= 0) and np.all(bombs >= 0),
            "Native route action, timing, or inventory mismatched its receipt")
    delta = np.diff(ticks)
    discounts = native_discount(delta, GAMMA)
    x = torch.from_numpy(reconstruct(frame, 0, n, 1))
    h = torch.from_numpy(hud)
    inputs = torch.cat((x.flatten(1), h.flatten(1)), dim=1)
    act = torch.from_numpy(action.copy()).long()
    features = []
    heads = []
    measured_lp = []
    measured_v = []
    with torch.inference_mode():
        for lo in range(0, n, 64):
            field, stock_pixels = x[lo:lo + 64].to(device).float() / 255, h[lo:lo + 64].to(device).float() / 255
            policy_head = actor(field, stock_pixels)
            heads.append(torch.cat(policy_head[:-1], dim=1).cpu())
            measured_lp.append(chosen(policy_head[:-1], act[lo:lo + 64].to(device)).cpu().numpy())
            measured_v.append(policy_head[-1][:, 0].cpu().numpy())
            camera = actor.parent.camera
            features.append(torch.cat((camera.policy[:-1](camera.spatial(field)), actor.hud(stock_pixels)), 1).cpu().numpy())
    lp_err = float(np.max(np.abs(np.concatenate(measured_lp) - behavior)))
    v_err = float(np.max(np.abs(np.concatenate(measured_v) - behavior_v)))
    require(lp_err < 8e-4 and v_err < 3e-4, "HUD warm start does not replay the original behavior")
    base = 4 * (1 - discounts) / ((1 - GAMMA) * STAGE_LENGTH)
    early_bombs = 0
    if prewave_cost:
        for event in row["native_spends"]:
            tick = event["tick"]
            if ticks[0] < tick < FIRST_ORDINARY_WAVE:
                step = int(np.searchsorted(ticks[1:], tick, side="left"))
                within_step = tick - ticks[step] - 1
                base[step] -= BOMB_VALUE * event["amount"] * GAMMA ** (within_step / 4)
                early_bombs += event["amount"]
    potential = spares.astype(np.float64) + 1
    if row["target"] == "letty_handoff":
        base[-1] += GAMMA ** (max(int(delta[-1]) - 4, 0) / 4) * (1 + BOMB_VALUE * int(bombs[-1]))
    else:
        require(row["target"] == "game_over_before_handoff", "Allow only genuine observed terminal routes")
        potential[-1] = 0.
    shaped = shape_progress(base, potential, discounts).astype(np.float32)
    visual = np.concatenate(features).astype(np.float64)
    status = torch.from_numpy(valid)
    return dict(seed=row["seed"], scene=row["scenario"], boundary=None, discounts=discounts, active=status,
                y=returns(shaped, 0., discounts), reward=shaped, vision=visual,
                prewave=torch.from_numpy((ticks[:-1] < FIRST_ORDINARY_WAVE) & valid),
                conditioned=np.column_stack((visual, spares[:-1], bombs[:-1], ticks[:-1]/STAGE_LENGTH,
                                             np.full(n, row["initial_spares"]))),
                tensors=(inputs, act, torch.from_numpy(behavior.astype(np.float32).sum(1)), torch.cat(heads)),
                audit=dict(seed=row["seed"], target=row["target"], scope=row["scenario"], decisions=n,
                           pure_actions=int(valid.sum()), initial_stock=row["original_initial_stock"],
                           final_stock=row["remaining_stock"], max_recomputed_logp_error=lp_err, max_recomputed_value_error=v_err,
                           penalized_original_prewave_bomb_units=early_bombs))


def swap_diagnostic(model, inputs, last_heads, device):
    field_width = int(np.prod(FIELD))
    n = len(inputs)
    counterpart = torch.roll(torch.arange(n), n // 2)
    changes = torch.any(inputs[:, field_width:] != inputs[counterpart, field_width:], dim=1)
    if not changes.any():
        return dict(distinct_hud_pairs=0, joint_kl=None)
    indexes = torch.nonzero(changes, as_tuple=True)[0]
    swaps = torch.cat((inputs[indexes, :field_width], inputs[counterpart[indexes], field_width:]), dim=1)
    *alternative, _ = logits_on(model, swaps, device)
    return dict(distinct_hud_pairs=len(indexes), joint_kl=sum(float(F.kl_div(
        after.log_softmax(1), before[indexes].softmax(1), reduction="batchmean"))
        for before, after in zip(last_heads, alternative, strict=True)))


def train(manifest_path, warm, parent_path, output, *, prewave_cost=False):
    plan, warm_report = load(manifest_path), load(warm / "report.json")
    require(plan["purpose"] == PURPOSE and plan["role"] == "train" and plan["behavior_sha256"] == sha(parent_path) == PARENT,
            "Expected independent TRAIN-only original route credits")
    rows = plan["rows"]
    require(len(rows) == 16 and {r["seed"] for r in rows} == (SEED_RANGES[0] | SEED_RANGES[1])
            and all(r["role"] == "train" and r["target"] != "awaiting_source_or_unqualified_original" for r in rows),
            "The signed two-stratum original roster is still collecting")
    cohort = [[r for r in rows if r["seed"] in expected] for expected in SEED_RANGES]
    healthy = [sum(r.get("healthy_arrival", False) for r in group) for group in cohort]
    accepted = [r for r in rows if r["admitted"]]
    require(len(accepted) >= 8 and any(r["target"] == "letty_handoff" for r in accepted), "Insufficient authentic goal evidence")
    if prewave_cost:
        require(len(accepted) == len(rows) and any(event["tick"] < FIRST_ORDINARY_WAVE
                 for row in accepted for event in row["native_spends"]),
                "This exploratory reward requires known endpoints on the whole train roster and real pre-wave Bomb events")
    else:
        require(any(2 <= count <= 6 for count in healthy), "The prospective healthy-arrival route frontier gate did not pass")
    require(warm_report["parent_sha256"] == PARENT and warm_report["validation_observed_class_gate_passed"]
            and warm_report["checkpoint_sha256"] == sha(warm / "hud-initialized.ts"), "Unexpected RGB warm start")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parent = torch.jit.load(str(parent_path), map_location="cpu").eval()
    initialization = torch.jit.load(str(warm / "hud-initialized.ts"), map_location="cpu").eval()
    actor = HudActorCritic(parent)
    # The classifier is a train-time auxiliary. The archived state dict binds it
    # as well as the frozen perception; replay every original behavior before PPO.
    state = torch.load(warm / "hud-initialized.pt", weights_only=True, map_location="cpu")
    require(all(torch.equal(state[key], value) for key, value in initialization.state_dict().items()),
            "HUD learner and saved runtime initialization disagree")
    actor.load_state_dict(state)
    actor.parent.requires_grad_(False)
    actor.hud.requires_grad_(False)
    actor.stock_classifier.requires_grad_(False)
    actor.to(device).eval()
    cases = [load_credit(manifest_path.parent, row, actor, device, prewave_cost=prewave_cost) for row in accepted]
    audit = crossfit(cases)
    packed = tuple(torch.cat(parts) for parts in zip(*(case["packed"] for case in cases), strict=True))
    eligible = torch.cat([case["active"] for case in cases])
    wrapped = PackedPolicy(actor)
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(parent_sha256=PARENT, warm_sha256=warm_report["checkpoint_sha256"], manifest_sha256=sha(manifest_path),
                    native_gamma=GAMMA, lambda_gae=.985, healthy_arrivals=healthy, spare_value=1., terminal_bomb_value=BOMB_VALUE,
                    potential="Unspent lives + the active life; zero at true exhaustion; retained as explicit terminal handoff credit.",
                    eligible_decisions=int(eligible.sum()), credits=[case["audit"] for case in cases],
                    reward_design=("Exploratory one-event penalty: native actual Bomb units used before the first enemy spawn. "
                                   "The policy receives only pixels; the frame cutoff is specific to this registered reset."
                                   if prewave_cost else "Prospective healthy-handoff frontier"),
                    prewave_cost_cutoff_native_tick=FIRST_ORDINARY_WAVE if prewave_cost else None,
                    prewave_cost_per_spent_bomb=BOMB_VALUE if prewave_cost else None,
                    joint_kl_cap=KL_CAP, seed=SEED, critic_crossfit=audit)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    epochs = optimize(wrapped, packed, device, kl_cap=KL_CAP, actor_mask=eligible)
    *logits, _ = logits_on(wrapped, packed[0], device)
    swaps = swap_diagnostic(wrapped, packed[0], logits, device)
    prewave = torch.cat([case["prewave"] for case in cases])
    old_bomb = packed[-1][:, -2:].softmax(1)[:, 1]
    new_bomb = logits[-1].softmax(1)[:, 1]
    bomb_diagnostic = dict(
        prewave_actor_decisions=int(prewave.sum()),
        prewave_parent_probability=float(old_bomb[prewave].mean()),
        prewave_fitted_probability=float(new_bomb[prewave].mean()),
        later_parent_probability=float(old_bomb[eligible & ~prewave].mean()),
        later_fitted_probability=float(new_bomb[eligible & ~prewave].mean()),
    )
    actor.cpu().eval()
    shots = packed[0][:4].float() / 255
    field, hud = shots.split((int(np.prod(FIELD)), int(np.prod(HUD_SHAPE))), 1)
    example = (field.reshape(-1, *FIELD), hud.reshape(-1, *HUD_SHAPE))
    export = output / "policy.ts"
    with torch.inference_mode():
        torch.jit.trace(actor, example).save(str(export))
        reloaded = torch.jit.load(str(export), map_location="cpu")
        require(all(torch.equal(a, b) for a, b in zip(reloaded(*example), actor(*example), strict=True)), "Exported route actor changed")
    torch.save(actor.state_dict(), output / "policy.pt")
    report = dict(policy_sha256=sha(export), protocol_sha256=sha(output / "protocol.json"), device=device,
                  updates=sum(row["optimizer_steps"] for row in epochs if row["accepted"]), epochs=epochs,
                  stock_swapped_action_kl=swaps, training_camera_bomb_probabilities=bomb_diagnostic,
                  decisions=len(packed[0]), scope="Route PPO candidate pending independent original validation")
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest_path", "warm", "parent_path", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prewave-cost", action="store_true")
    args = parser.parse_args()
    train(args.manifest_path, args.warm, args.parent_path, args.output, prewave_cost=args.prewave_cost)
