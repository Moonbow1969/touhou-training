"""Compare miss-clock and direct-contact credit in an original TH07 PPO update."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_stage1_movement_head import hidden
from scripts.score_th07_ordinary_contact_training import events, qualified_ticks
from scripts.th07_phase_reward import load_labels, native_damage_reward
from scripts.th07_retail_fragment_intake import HEADS, PARENT, camera_rows, require, sha, table
from scripts.th08_camera_history import reconstruct
from scripts.train_full_resolution_camera_ppo import chosen


ROSTERS = (
    ("th07-ordinary-contact-train", "5dfa48899491d612fc2f46a6f5928b04ef92baeaffd85c65c40930b121b81ffb"),
    ("th07-ordinary-contact-expansion", "82331bea0673bc26004b5c9deb4afa298cf3738716080941869162d9194e64c4"),
)
ROOT_EXPANSION = (
    ("th07-ordinary-contact-ack-pilot", "77eebf40602438fdffe6fd7238d82af680382a65e7621f920fd8c298dd0de18d"),
    ("th07-ordinary-contact-fast-read-pilot", "716f1e3f0611696742124a4bf8890750a588196933dba5097cacd3e1b6b24b47"),
    ("th07-ordinary-contact-fast-read-extension", "0ca41ffe1969c27606e7fb6c710e8228bf65811acfdd410a428b5d5fd1d058a3"),
)
SEED = 21770800
GAMMA, LAMBDA = .999, .99
LENGTH, COST = 10694, 1.
EPOCHS, RATE, BATCH = 3, .0003, 256
KL_CAP, BOMB_KL_CAP = .002, .0005
HEAD_KL_CAPS = (.0011, .0002, .0002, BOMB_KL_CAP)
ARMS = ("miss", "contact")


def load(path):
    return json.loads(path.read_bytes())


def write(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def print_row(row):
    print(json.dumps(row, sort_keys=True), flush=True)


class OriginalPolicyUpdate(nn.Module):
    def __init__(self, parent, delta):
        super().__init__()
        self.parent = parent
        self.delta = delta

    def forward(self, images):
        original = self.parent(images)
        increments = self.delta(hidden(self.parent, images)).split(HEADS, dim=1)
        heads = tuple(head + increment for head, increment in zip(original[:4], increments))
        return (*heads, original[4])


class FusedOriginalPolicyUpdate(nn.Module):
    def __init__(self, root, upstream, delta):
        super().__init__()
        self.parent = root
        self.upstream = nn.ModuleList(upstream)
        self.delta = delta

    def forward(self, images):
        features = hidden(self.parent, images)
        logits = list(self.parent.camera.policy.children())[-1](features)
        for layer in self.upstream:
            logits = logits + layer(features)
        return (*((logits + self.delta(features)).split(HEADS, dim=1)), self.parent.value(features))


def features_and_updates(original):
    residuals = []
    while not hasattr(original, "camera"):
        if hasattr(original, "upstream"):
            residuals.extend((original.delta, *reversed(list(original.upstream.children()))))
        else:
            residuals.append(original.delta)
        original = original.parent
    return original, list(reversed(residuals))


def fuse_linear_export(original, upstream, delta):
    fused = deepcopy(original).eval()
    last = list(fused.camera.policy.children())[-1]
    with torch.no_grad():
        for layer in (*upstream, delta):
            last.weight.add_(layer.weight)
            last.bias.add_(layer.bias)
    return fused


def rewards(tick, end, onsets, arm, *, reached_stage_two):
    cutoff = np.r_[tick[1:], end]
    duration = cutoff - tick
    discount = GAMMA ** (duration / 4.)
    reward = 4 * (1 - discount) / ((1 - GAMMA) * LENGTH)
    if reached_stage_two:
        reward[-1] += GAMMA ** ((duration[-1] - 1) / 4.)
    penalty = np.zeros(len(tick))
    for event in onsets:
        if event["disposition"] != "committed_miss":
            continue
        hit, miss = event["contact_tick"], event["subsequent_tick"]
        when = miss if arm == "miss" else hit
        index = np.searchsorted(cutoff, when, side="left")
        require(index < len(tick) and tick[index] < when <= cutoff[index], "Physical event outside sampled controls")
        penalty[index] += COST
        # Keep the full return from an earlier decision unchanged across timings.
        intra = GAMMA ** ((miss - tick[index] - 1) / 4.)
        reward[index] -= COST * intra
    return reward, discount, duration, float(penalty.sum())


def intake(study, registration, lane, certified, base, root, device, behavior_sha):
    seed = lane["seed"]
    folder = study / "raw" / f"{seed}-parent"
    transfer_path = folder / "source-transfer.json"
    transfer = load(transfer_path)
    disposition, receipt = (load(folder / name) for name in ("disposition.json", "verified.json"))
    require(sha(transfer_path) == certified["source_transfer_sha256"]
            and transfer["seed"] == seed and transfer["protocol_sha256"] == registration
            and all(disposition[k] == v for k, v in lane.items())
            and disposition["role"] == "train" and disposition["sha256"] == behavior_sha
            and disposition["status"] == "verified" and receipt["passed"]
            and sha(folder / "verified.json") == disposition["verified_sha256"]
            and receipt["terminal_continues"] == 0
            and receipt["exact_fraction"] == 1 and receipt["skipped_decisions"] == 0
            and receipt["score_proof"]["score_confirmed"], "Missing TRAIN, exact control, or physical endpoint proof")
    require(all(sha(folder / k) == v for k, v in transfer["member_sha256"].items()), "Original archive changed")
    side = folder / "contact-observer"
    signed = load(side / "sidecar-transfer.json")
    require(signed == certified["sidecar"] == disposition["contact_sidecar_sha256"]
            and all(sha(side / k) == v for k, v in signed.items()), "Physical contact archive changed")
    slots = list(struct.iter_unpack("<HH", (folder / "record-stage1.bin").read_bytes()[44:]))
    clock, _, _ = qualified_ticks(side / "original-contact.csv", slots)
    onsets = events(clock)
    require(onsets == certified["direct_contact_events"] and all(e["disposition"] != "unresolved" for e in onsets),
            "The linked actual contact outcome does not reproduce")
    native_all = table(folder / "native-input.csv")
    require(np.all(native_all["rank"] == 1)
            and np.all(native_all["shot"] == 0) and not native_all["continues"].any(), "Unexpected original game mode")
    native = native_all[native_all["stage"] == 1]
    reached_stage_two = bool(receipt["stage2"])
    after = native_all[(native_all["stage"] == 2) & ((native_all["flags"] & 4) != 0) & (native_all["retry"] == 0)]
    require(reached_stage_two == bool(len(after)) and len(native)
            and np.all(native["shot"] == 0) and not native["continues"].any(), "Unexpected original game mode")
    misses = native["tick"][np.flatnonzero(np.diff(native["misses"]) > 0) + 1].tolist()
    require(misses == [e["subsequent_tick"] for e in onsets if e["disposition"] == "committed_miss"],
            "Original miss counter and contact dispositions disagree")
    controls, applied = (table(folder / name) for name in ("controls.csv", "applied.csv"))
    with np.load(folder / "policy-trace.npz", allow_pickle=False) as data:
        trace = {k: data[k] for k in data.files}
    original_states = camera_rows(native_all, controls, applied, trace)
    in_stage = original_states["stage"] == 1
    n = int(in_stage.sum())
    require(n >= 2 and in_stage[:n].all() and not in_stage[n:].any(),
            "Stage 1 is not one complete prefix of the verified original")
    states = original_states[:n]
    trace = {k: v[:n] for k, v in trace.items()}
    controls, applied = controls[:n], applied[:n]
    frames, tick = trace["frames"], trace["native_tick"]
    action = torch.from_numpy(trace["action"]).long()
    encoded, observed, logged_value = [], [], []
    camera = torch.from_numpy(reconstruct(frames, 0, len(frames), 1))
    with torch.inference_mode():
        for block in torch.arange(len(tick)).split(96):
            img = camera[block].to(device).float() / 255.
            actual = base(img)
            observed.append(torch.cat(actual[:4], dim=1).cpu())
            encoded.append(hidden(root, img).cpu())
            logged_value.append(actual[4][:, 0].cpu())
    x, logits, values = tuple(torch.cat(seq).clone() for seq in (encoded, observed, logged_value))
    lp = torch.from_numpy(trace["logp"])
    lp_error = float((chosen(logits.split(HEADS, dim=1), action) - lp).abs().max())
    v_error = float(np.max(np.abs(values.numpy() - trace["value"])))
    require(lp_error <= 8e-4 and v_error <= 3e-4, "Camera parent fails its archived action likelihood or value")
    end = int(receipt["stage1_native_ticks"])
    by_arm = {arm: rewards(tick, end, onsets, arm, reached_stage_two=reached_stage_two) for arm in ARMS}
    r0, discount, duration, cost = by_arm["miss"]
    r1, _, _, moved = by_arm["contact"]
    require((duration[:-1] == 4).all() and 1 <= duration[-1] <= 4 and cost == moved == len(misses)
            and (states[0]["lives"], states[0]["bombs"]) == (2, 3), "Unexpected physical interval, stock, or penalty count")
    move, focus, shot, bomb = action.numpy().T
    requested = np.array([16, 0, 32])[move // 3] | np.array([64, 0, 128])[move % 3] | 4 * focus | shot | 2 * bomb
    require(np.array_equal(requested, controls["requested"]) and np.array_equal(requested, applied["requested_word"]),
            "Physical controller command and policy sample do not match")
    for first, dt, word in zip(tick, duration, requested, strict=True):
        require(first + dt < len(slots) and all((slots[i][0] & 247) == word for i in range(first + 1, first + dt + 1)),
                f"Original consumed word differs at {seed}:{first}")
    fully_locked = np.asarray([all(clock.get(i, {}).get("state") == 2 for i in range(t, t + dt))
                              for t, dt in zip(tick, duration, strict=True)])
    pre = np.asarray([any(8 <= event["contact_tick"] - t <= 48 for event in onsets) for t in tick])
    native_cast_changes = np.diff(native["bombs_used"])
    require((native_cast_changes >= 0).all(), "Native spent Bomb counter went backwards")
    cast_ticks = native["tick"][1:][native_cast_changes > 0]
    cast_units = native_cast_changes[native_cast_changes > 0]
    saved_ticks = {e["subsequent_tick"] for e in onsets if e["disposition"] == "deathbomb"}
    require(saved_ticks.issubset(set(cast_ticks)), "Witnessed decision-window rescue had no actual native consumption")
    spend = np.zeros(len(tick))
    for native_tick, amount in zip(cast_ticks, cast_units, strict=True):
        if native_tick in saved_ticks:
            continue
        slot = np.searchsorted(np.r_[tick[1:], end], native_tick, side="left")
        require(slot < len(tick) and tick[slot] < native_tick, "Native Bomb spend does not map to the acted interval")
        spend[slot] += amount * GAMMA ** ((native_tick - tick[slot] - 1) / 4.)
    discounted = np.r_[1., np.cumprod(discount[:-1])]
    require(abs(discounted @ (r0 - r1)) < 1e-10, "Retiming changed the starting discounted payoff")
    return dict(seed=seed, x=x, old=logits, action=action, lp=lp.float(), locked=torch.from_numpy(fully_locked), tick=tick,
                pre=torch.from_numpy(pre), spend=spend,
                r={"miss": r0, "contact": r1}, discount=discount, duration=duration,
                audit=dict(seed=seed, decisions=len(x), stage1_end_tick=end, native_bombs=int(native[-1]["bombs_used"]),
                           native_stage2=reached_stage_two,
                           stage2_stock=[int(after[0][k]) for k in ("lives", "bombs")] if reached_stage_two else None,
                           terminal_stock=[int(native_all[-1]["lives"]), int(native_all[-1]["bombs"])], onsets=onsets,
                           costable_nonrescue_casts=int(cast_units.sum() - len(saved_ticks)), rescued_casts=len(saved_ticks),
                           discounted_start_return=float(discounted @ r0), maximum_logp_error=lp_error,
                           maximum_value_error=v_error, raw_stage_sha256=sha(folder / "record-stage1.bin"),
                           source_sha256=sha(transfer_path)))


def backward(signal, discount):
    result = np.empty(len(signal))
    future = 0.
    for i in range(len(signal) - 1, -1, -1):
        future = signal[i] + discount[i] * future
        result[i] = future
    return result


def add_advantages(sources, *, protected, bomb_spend_cost):
    features = [np.column_stack((e["x"].numpy(), np.ones(len(e["x"])))) for e in sources]
    reward = {arm: [e["r"][arm] for e in sources] for arm in ARMS}
    if bomb_spend_cost:
        reward["bomb_conservation"] = [e["r"]["miss"] - bomb_spend_cost * e["spend"] for e in sources]
    targets = {arm: [backward(r, e["discount"]) for r, e in zip(reward[arm if protected else "miss"], sources, strict=True)]
               for arm in reward}
    for i, e in enumerate(sources):
        x = np.concatenate([z for j, z in enumerate(features) if j != i])
        ridge = np.diag(np.r_[np.full(x.shape[1] - 1, 5.), 0.])
        trace_decay = e["discount"] * LAMBDA ** (e["duration"] / 4.)
        e["adv"], e["audit"]["value_rmse"] = {}, {}
        for arm, returns in targets.items():
            y = np.concatenate([z for j, z in enumerate(returns) if j != i])
            value = features[i] @ np.linalg.solve(x.T @ x + ridge, x.T @ y)
            tail = np.r_[value[1:], 0.]
            e["adv"][arm] = torch.from_numpy(backward(reward[arm][i] + e["discount"] * tail - value, trace_decay)).float()
            e["audit"]["value_rmse"][arm] = float(np.sqrt(np.mean((value - returns[i])**2)))


def actor_batches(sources, arm, scale, device, protected):
    advantage = torch.cat([e["adv"][arm] for e in sources]).to(device) / scale
    if not protected:
        return advantage - advantage.mean(), None
    bomb = torch.cat([e["adv"].get("bomb_conservation", e["adv"]["miss"]) for e in sources]).to(device) / scale
    unlocked = ~torch.cat([e["locked"] for e in sources]).to(device)
    advantage = advantage - advantage[unlocked].mean()
    bomb = bomb - bomb.mean()
    return torch.stack((advantage, advantage, advantage, bomb), 1), torch.stack(
        (unlocked, unlocked, unlocked, torch.ones_like(unlocked)), 1)


def kl(old, fitted):
    return torch.stack([(p.exp() * (p - q)).sum(1) for p, q in
                        zip(old, [h.log_softmax(1) for h in fitted.split(HEADS, dim=1)], strict=True)], dim=1)


def optimize(sources, arm, scale, device, protected):
    x, logits, action, old_lp = (torch.cat([e[key] for e in sources]).to(device) for key in ("x", "old", "action", "lp"))
    advantage, mask = actor_batches(sources, arm, scale, device, protected)
    old = tuple(z.log_softmax(1) for z in logits.split(HEADS, dim=1))
    layer = nn.Linear(x.shape[1], sum(HEADS), device=device)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    optimizer = torch.optim.Adam(layer.parameters(), lr=RATE)
    generator = torch.Generator().manual_seed(SEED)
    log = []
    for epoch in range(EPOCHS):
        previous = deepcopy(layer.state_dict())
        for index in torch.randperm(len(x), generator=generator).split(BATCH):
            j = index.to(device)
            fitted = logits[j] + layer(x[j])
            new_lp = chosen(fitted.split(HEADS, dim=1), action[j])
            log_ratio = new_lp - old_lp[j]
            ratio = log_ratio.exp() if protected else log_ratio.sum(1).exp()
            terms = torch.minimum(ratio * advantage[j], ratio.clamp(.9, 1.1) * advantage[j])
            surrogate = (terms * mask[j]).mean(0).sum() if protected else terms.mean()
            anchor = kl(tuple(p[j] for p in old), fitted).sum(1).mean()
            loss = -surrogate + .05 * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            proposed = deepcopy(layer.state_dict())
            for fraction in (1., .5, .25, .125, .0625, 0.):
                for name, parameter in layer.named_parameters():
                    parameter.copy_(previous[name].lerp(proposed[name], fraction))
                fitted = logits + layer(x)
                by_head = kl(old, fitted).mean(0)
                if protected:
                    break
                if by_head.sum() <= KL_CAP and by_head[-1] <= BOMB_KL_CAP:
                    break
            if protected:
                splits = np.r_[0, np.cumsum(HEADS)]
                fractions = []
                for head, cap in enumerate(HEAD_KL_CAPS):
                    at = slice(splits[head], splits[head + 1])
                    for head_fraction in (1., .5, .25, .125, .0625, 0.):
                        for name, parameter in layer.named_parameters():
                            parameter[at].copy_(previous[name][at].lerp(proposed[name][at], head_fraction))
                        candidate = logits[:, at] + layer(x)[:, at]
                        current = old[head]
                        current_kl = (current.exp() * (current - candidate.log_softmax(1))).sum(1).mean()
                        if current_kl <= cap:
                            break
                    fractions.append(head_fraction)
                fitted = logits + layer(x)
                by_head = kl(old, fitted).mean(0)
                fraction = fractions
            ratio = (chosen(fitted.split(HEADS, dim=1), action) - old_lp).sum(1).exp()
            record = dict(arm=arm, epoch=epoch + 1, fraction=fraction, mean_joint_kl=float(by_head.sum()),
                          mean_kl_by_head=by_head.tolist(), clip_fraction=float(((ratio < .9) | (ratio > 1.1)).float().mean()),
                          mean_ratio=float(ratio.mean()), scale=float(scale), standardized_advantage_std=float(advantage.std()))
            print_row(record)
            log.append(record)
    return layer.cpu().eval(), log


def policy_gradient(sources, arm, scale, device, region=None):
    x, logits, action = (torch.cat([e[key] for e in sources]).to(device) for key in ("x", "old", "action"))
    dummy = nn.Linear(x.shape[1], sum(HEADS), device=device)
    nn.init.zeros_(dummy.weight)
    nn.init.zeros_(dummy.bias)
    adv, mask = actor_batches(sources, arm, scale, device, True)
    lp = chosen((logits + dummy(x)).split(HEADS, dim=1), action)
    terms = lp * adv * mask
    if region is not None:
        terms = terms[region.to(device)]
    gradient = torch.autograd.grad(terms.mean(0).sum(), tuple(dummy.parameters()))
    return torch.cat((gradient[0], gradient[1][:, None]), 1)


def mechanism(sources, scale, device):
    pre = torch.cat([e["pre"] for e in sources])
    a, b = (torch.cat([e["adv"][arm] for e in sources]) for arm in ARMS)
    derivatives = [policy_gradient(sources, arm, scale, device) for arm in ARMS]
    parts = [gradient.split(HEADS, dim=0) for gradient in derivatives]
    return dict(precontact_8_to_48_native_ticks=int(pre.sum()),
                precontact_advantage_rms_delta=float((a[pre] - b[pre]).square().mean().sqrt()),
                fully_locked_rows_excluded_nonbomb_only=int(sum(e["locked"].sum() for e in sources)),
                gradient_cosine_joint=float(F.cosine_similarity(*(row.flatten() for row in derivatives), dim=0)),
                gradient_cosine_by_head=[float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
                                         for a, b in zip(*parts, strict=True)])


def add_boss_damage(sources, labels, scale, device):
    ordinary_gradient = policy_gradient(sources, "contact", scale, device)
    ordinary_advantage = torch.cat([e["adv"]["contact"] for e in sources])
    changed = set()
    masks = []
    for e in sources:
        seed = e["seed"]
        if seed not in labels:
            masks.append(torch.zeros(len(e["tick"]), dtype=torch.bool))
            continue
        signed = labels[seed]
        require(signed["source_transfer_sha256"] == e["audit"]["source_sha256"],
                "A reward observation belongs to a different physical original")
        reward, details = native_damage_reward(e["tick"], e["duration"], signed, GAMMA)
        require(details["qualified_damage_ticks"] > 0, "No qualified lower boss health in a labeled credit")
        for arm in ARMS:
            e["r"][arm] += reward
        e["audit"]["letty_damage_reward"] = details
        changed.add(seed)
        first = min(row["first_witnessed_tick"] for row in signed["events"])
        last = max(row["native_tick"] for row in signed["events"])
        masks.append(torch.from_numpy((e["tick"] >= first) & (e["tick"] <= last)))
    require(changed == labels.keys(), "Damage labels do not match the admitted original credit roster")
    observed = torch.cat(masks)
    require(observed.any(), "No original decisions within a qualified phase-progress interval")
    old_local = policy_gradient(sources, "contact", scale, device, observed)
    add_advantages(sources, protected=True, bomb_spend_cost=0.)
    new_gradient = policy_gradient(sources, "contact", scale, device)
    new_local = policy_gradient(sources, "contact", scale, device, observed)
    after = torch.cat([e["adv"]["contact"] for e in sources])
    deltas = ordinary_advantage - after
    return dict(admitted_sourced_boss_traces=len(changed), unchanged_reward_without_witness=len(sources) - len(changed),
                decisions_between_first_and_last_witnessed_damage=int(observed.sum()),
                matched_advantage_rms=float(deltas.square().mean().sqrt()),
                matched_local_advantage_rms=float(deltas[observed].square().mean().sqrt()),
                local_gradient_cosine=float(F.cosine_similarity(old_local.flatten(), new_local.flatten(), dim=0)),
                paired_initial_gradient_cosine=float(F.cosine_similarity(ordinary_gradient.flatten(), new_gradient.flatten(), dim=0)))


def run(study, parent, output, device, protected, next_registration, extra_registration,
        momentum_registration, child_registration, bomb_spend_cost, root_expanded,
        root_momentum_registration, root_entropy_registration, local_rollout_host, damage_manifest, damage_registration):
    require(0 <= bomb_spend_cost <= .1 and (protected or not bomb_spend_cost),
            "The Bomb-only cost requires protected factorized PPO and the small registered range")
    behavior_sha = sha(parent)
    rosters = ROSTERS
    require(bool(damage_manifest) == bool(damage_registration)
            and (not damage_manifest or (protected and root_expanded and not bomb_spend_cost and not local_rollout_host)),
            "A matched boss-damage update requires the same protected root behavior without another reward experiment")
    require(root_expanded or not any((root_momentum_registration, root_entropy_registration)),
            "Only the original behavior root uses the root-specific original rosters")
    require(not local_rollout_host or (next_registration and extra_registration and momentum_registration
                                        and protected and not bomb_spend_cost),
            "A local update must share the exact no-cost three-host PPO protocol")
    if root_expanded:
        require(protected and behavior_sha == PARENT
                and not any((next_registration, extra_registration, momentum_registration, child_registration)),
                "Root expansion requires one exact protected source behavior")
        rosters += ROOT_EXPANSION
        for name, digest in (("th07-contact-ppo-root-momentum", root_momentum_registration),
                             ("th07-contact-ppo-root-entropy", root_entropy_registration)):
            if not digest:
                continue
            registry = study / name / "protocol.json"
            plan = load(registry)
            require(sha(registry) == digest and plan["role"] == "train" and plan["actor_sha256"] == PARENT,
                    "Additional physical root enrollment changed")
            rosters += ((name, digest),)
    elif child_registration:
        require(protected and not any((next_registration, extra_registration, momentum_registration)),
                "A new behavior cannot mix with an earlier PPO rollout generation")
        name = "th07-contact-ppo-generation-three-train"
        roster = study / name / "protocol.json"
        behavior_report = study / "th07-contact-timed-ppo-generation-two" / "report.json"
        parent_report = load(behavior_report)
        enrolled = load(roster)
        require(sha(roster) == child_registration and enrolled["role"] == "train"
                and enrolled["actor_sha256"] == behavior_sha == parent_report["arms"]["contact"]["policy_sha256"]
                and enrolled["fit_sha256"] == sha(behavior_report)
                and enrolled["parent_generation"] == parent_report["parent_sha256"],
                "Latest original TRAIN data does not match its exact behavior checkpoint")
        rosters = ((name, child_registration),)
    elif next_registration:
        name = "th07-contact-ppo-next-train"
        next_protocol = study / name / "protocol.json"
        require(protected and sha(next_protocol) == next_registration, "Follow-up update requires an unchanged TRAIN registration")
        research = load(next_protocol)
        require(research["role"] == "train" and research["parent_generation"] == PARENT
                and research["actor_sha256"] == behavior_sha
                and behavior_sha != PARENT, "Follow-up training behavior was not independently enrolled")
        rosters = [(name, next_registration)]
        for extra, digest in (("th07-contact-ppo-train-scale-pilot", extra_registration),
                              ("th07-contact-ppo-train-momentum", momentum_registration)):
            if not digest:
                continue
            extra_path = study / extra / "protocol.json"
            require(sha(extra_path) == digest and load(extra_path)["actor_sha256"] == behavior_sha
                    and load(extra_path)["role"] == "train", "Additional original observations did not use the exact training actor")
            rosters.append((extra, digest))
    else:
        require(behavior_sha == PARENT and not extra_registration and not momentum_registration,
                "Wrong original camera parent")
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    base = torch.jit.load(str(parent), map_location=device).eval()
    root, upstream = features_and_updates(base)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    output.mkdir(exist_ok=False)
    plan = dict(role="train", parent_sha256=behavior_sha, rosters=dict(rosters), arms=ARMS, epochs=EPOCHS, batch=BATCH,
                lr=RATE, gamma_per_four_native_ticks=GAMMA, lambda_per_four_native_ticks=LAMBDA, miss_cost=COST,
                joint_kl_cap=KL_CAP, bomb_kl_cap=BOMB_KL_CAP, device=str(device), protected=protected,
                bomb_spend_cost=bomb_spend_cost,
                reward="Four-tick native progress integrated over actual duration, one unit at a verified physical Stage 2 entry, "
                       "and one loss for every committed miss. An original Stage 2 entry is an absorbing success for the Stage 1 objective. "
                       "The contact arm assigns that loss to the first witnessed vulnerable contact decision, preserving earlier discounted payoff. "
                       "There is no penalty for a rescued contact, no generic Bomb penalty, and zero terminal bootstrap.",
                model="Frozen legacy camera and value. Zero-initialized linear logit residual on all four sampled action heads; "
                       "leave-one-original-out ridge value nuisance is used only during actor fitting.")
    if local_rollout_host:
        plan["local_rollout_host"] = local_rollout_host
    if protected:
        plan.update(head_kl_caps=HEAD_KL_CAPS,
                    bomb="Both arms use the exact same miss-clock values and advantages for Bomb. PPO clips each factor "
                         "independently. Other action likelihood terms are excluded only through fully certified contact-lock "
                         "intervals. Their critics use the corresponding reward chronology.")
    if bomb_spend_cost:
        plan["conservation"] = ("Only the Bomb advantage includes a cost per verified original Bomb expenditure. "
                                "Official deathbomb rescues and sampled inputs that spend no item carry zero cost. "
                                "The other heads and the shared updated-actor KL anchors use unchanged targets.")
    if damage_manifest:
        plan.update(damage_registration=damage_registration,
                    damage_reward="Verified within-phase Letty HP drops receive 0.25 times the fraction of observed entry HP, "
                                  "scaled in native time. No HP bonus is claimed for unavailable evidence or transition resets. "
                                  "Use the control advantage scale and identical model update settings.")
    write(output / "protocol.json", plan)
    sources = []
    exclusions = []
    for name, digest in rosters:
        dataset = study / name
        require(sha(dataset / "protocol.json") == digest, "Original registration changed")
        summary = load(dataset / "direct-contact-summary.json")
        require(summary["parent_sha256"] == behavior_sha and summary["protocol_sha256"] == digest, "Contact report has wrong provenance")
        for lane, proof in zip(load(dataset / "protocol.json")["lanes"], summary["originals"], strict=True):
            if local_rollout_host and lane["host"] != local_rollout_host:
                continue
            require(lane["seed"] == proof["seed"] and proof["contact_input_qualified"], "Original role or contact admission differs")
            if next_registration or child_registration or root_expanded:
                case = dataset / "raw" / f"{lane['seed']}-parent"
                receipt_path = case / "verified.json"
                receipt = load(receipt_path)
                require(sha(case / "source-transfer.json") == proof["source_transfer_sha256"]
                        and sha(receipt_path) == load(case / "disposition.json")["verified_sha256"],
                        "The complete original proof changed before timing admission")
                if receipt["exact_fraction"] != 1 or receipt["skipped_decisions"]:
                    excluded = dict(seed=lane["seed"], reason="Not a complete exact four-tick behavior tape",
                                    exact_fraction=receipt["exact_fraction"], skipped_decisions=receipt["skipped_decisions"],
                                    original_receipt_sha256=sha(receipt_path))
                    exclusions.append(excluded)
                    print_row(excluded)
                    continue
            s = intake(dataset, digest, lane, proof, base, root, device, behavior_sha)
            sources.append(s)
            print_row(s["audit"])
    require(len(sources) >= 3, "Insufficient complete exact original TRAIN credits")
    add_advantages(sources, protected=protected, bomb_spend_cost=bomb_spend_cost)
    a, b = (torch.cat([e["adv"][arm] for e in sources]) for arm in ARMS)
    scale = torch.cat((a, b)).std()
    damage_diagnostic = None
    if damage_manifest:
        damage_diagnostic = add_boss_damage(sources, load_labels(damage_manifest, damage_registration), scale, device)
        a, b = (torch.cat([e["adv"][arm] for e in sources]) for arm in ARMS)
    layers, arms = {}, {}
    for arm in ARMS:
        layers[arm], history = optimize(sources, arm, scale, device, protected)
        arms[arm] = dict(optimizer=history)
    x, logits = (torch.cat([e[key] for e in sources]) for key in ("x", "old"))
    with torch.no_grad():
        delta = {arm: layers[arm](x) for arm in ARMS}
        p = [(logits + delta[arm]).split(HEADS, dim=1) for arm in ARMS]
        tv = torch.stack([(u.softmax(1) - v.softmax(1)).abs().sum(1) / 2 for u, v in zip(*p, strict=True)], dim=1)
        if protected:
            require(torch.equal(layers["miss"].weight[-2:], layers["contact"].weight[-2:])
                    and torch.equal(layers["miss"].bias[-2:], layers["contact"].bias[-2:]),
                    "The shared deathbomb credit unexpectedly changed Bomb across arms")
    base.cpu()
    sample = torch.rand(3, 2, 112, 96)
    for arm, layer in layers.items():
        fused = bool(next_registration or child_registration or root_expanded)
        actor = (FusedOriginalPolicyUpdate(root, upstream, layer) if fused else OriginalPolicyUpdate(base, layer)).eval()
        path = output / f"{arm}.ts"
        with torch.no_grad():
            export = (fuse_linear_export(root, upstream, layer) if fused
                      else torch.jit.trace(actor, sample[:1]))
            export.save(str(path))
            native = torch.jit.load(str(path))(sample)
            require(all(torch.allclose(u, v, atol=3e-5, rtol=3e-5) for u, v in zip(actor(sample), native, strict=True)),
                    "Export changes the original actor ABI")
            if fused:
                reference = OriginalPolicyUpdate(root, layer).eval()
                z = hidden(root, sample)
                current = base(sample)
                expected = [u + v for u, v in zip(current[:4], reference.delta(z).split(HEADS, dim=1), strict=True)]
                discrepancy = max(float((a - b).abs().max()) for a, b in zip(expected, native[:4], strict=True))
                require(discrepancy <= 1e-5 and torch.allclose(native[4], current[4], rtol=1e-6, atol=1e-6),
                        "Fused deployment path changed expected frozen logits")
                arms[arm]["fused_forward_max_logit_difference"] = discrepancy
        arms[arm]["policy_sha256"] = sha(path)
    report = dict(plan, arms=arms, sources=[e["audit"] for e in sources], technical_exclusions=exclusions, original_decisions=len(x),
                  native_contacts=sum(len(e["audit"]["onsets"]) for e in sources),
                  raw_advantage_difference_rms=float((a - b).square().mean().sqrt()),
                  raw_advantage_correlation=float(torch.corrcoef(torch.stack((a, b)))[0, 1]),
                  between_arm_mean_tv_by_head=tv.mean(0).tolist(),
                  between_arm_p99_tv_by_head=torch.quantile(tv, .99, dim=0).tolist(),
                  wall_seconds=time.monotonic() - started)
    if protected:
        report["mechanism"] = mechanism(sources, scale, device)
    if damage_diagnostic is not None:
        report["damage_diagnostic"] = damage_diagnostic
    write(output / "report.json", report)
    print_row(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "parent", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--protected", action="store_true")
    parser.add_argument("--next-registration")
    parser.add_argument("--extra-registration")
    parser.add_argument("--momentum-registration")
    parser.add_argument("--child-registration")
    parser.add_argument("--bomb-spend-cost", type=float, default=0.)
    parser.add_argument("--root-expanded", action="store_true")
    parser.add_argument("--root-momentum-registration")
    parser.add_argument("--root-entropy-registration")
    parser.add_argument("--local-rollout-host", choices=("accelerator", "endeavor", "momentum"))
    parser.add_argument("--damage-manifest", type=Path)
    parser.add_argument("--damage-registration")
    run(**vars(parser.parse_args()))
