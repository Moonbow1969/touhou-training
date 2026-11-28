"""Fit and score a learned semi-Markov movement head on authenticated TH07 TRAIN replays."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.audit_th07_factorized_dwell import AUTHOR_IDS, HUMAN_INDEX, SECOND_BANK, SEEDS, WAVE, physical_trace
from scripts.direction_switch_head import DirectionSwitchHead
from scripts.fit_th07_focus_only import write
from scripts.fit_th07_stage1_movement_head import hidden
from scripts.th07_retail_bank import direction, training_stages
from scripts.th07_retail_fragment_intake import PARENT, frame_pairs, require, sha


FEATURE_CACHE = "5d0cb6752b50d562b79ff7dd4bb58fa2d1cad4d73b5c71a7e165a36dca3fad75"
FEATURE_PROVENANCE = "5d96918420983de1c8d2c4c471c19e0393168f4c895b8a1a3be916ec90bb6413"
DWELL_AUDIT = "78d83000d2c9c9ed692147889dbae171f3d9947ac37d41b81db0d55bab2ca033"
ARCHIVED_SCALAR = "ac21f51ecda2763ae348a9f4f96c06d1159e19263ecbc75ea311d422f6472d15"
SEED = 21770800
UPDATES = 400
PER_TRAIN_AUTHOR = 48
REPLAY_REPLICATES = 8
MAX_AGE = 24
NEUTRAL = 4
MASS_WEIGHT = .25
HORIZON = 4


class AsymmetricHead(nn.Module):
    """Produce the exact normalized probability of each of nine movement actions."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(138, 32)
        self.residual = nn.Linear(32, 13)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, features, logits, previous, age):
        previous_index = previous[:, None]
        mode = F.one_hot(previous, 9).to(features.dtype)
        duration = torch.log1p(age.clamp(1, MAX_AGE)).to(features.dtype)[:, None]
        delta = self.residual(F.gelu(self.hidden(torch.cat((features, mode, duration), 1))))
        directions = torch.arange(9, device=logits.device).expand_as(logits)
        eligible = (directions != previous_index) & (directions != NEUTRAL)
        other = logits.masked_fill(~eligible, -torch.inf)
        moving_mass = torch.logsumexp(other, 1)
        stays = logits.gather(1, previous_index).flatten()
        was_neutral = previous == NEUTRAL
        group_mask = torch.stack((torch.ones_like(was_neutral), ~was_neutral, was_neutral, ~was_neutral), dim=1)
        base_group = torch.stack((stays, logits[:, NEUTRAL], moving_mass, moving_mass), dim=1)
        group = F.log_softmax((base_group + delta[:, :4]).masked_fill(~group_mask, -torch.inf), dim=1)
        changed = F.log_softmax(other + delta[:, 4:], dim=1)
        change_mass = torch.where(was_neutral, group[:, 2], group[:, 3])
        changed = changed + change_mass[:, None]
        neutral = torch.full_like(previous_index, NEUTRAL)
        neutral_mass = torch.where(was_neutral, group[:, 0], group[:, 1])
        return changed.scatter(1, neutral, neutral_mass[:, None]).scatter(1, previous_index, group[:, :1])


class NativeHead(nn.Module):
    def __init__(self, frozen, movement):
        super().__init__()
        self.frozen = frozen
        self.movement = movement

    def forward(self, camera, previous_direction, elapsed_four_tick_decisions):
        *layers, last = list(self.frozen.camera.policy.children())
        features = self.frozen.camera.spatial(camera)
        for layer in layers:
            features = layer(features)
        heads = last(features)
        move = self.movement(features, heads[:, :9], previous_direction, elapsed_four_tick_decisions)
        return move, heads[:, 9:11], heads[:, 11:13], heads[:, 13:15], self.frozen.value(features)


def exact_ages(words, ticks):
    # A direction request at clock t first affects the original replay word at index t.
    result = np.empty(len(ticks), dtype=np.int64)
    for offset in range(HORIZON):
        sample = direction(words[offset::HORIZON])
        age = np.ones(len(sample), dtype=np.int64)
        for i in range(1, len(sample)):
            if sample[i] == sample[i-1]:
                age[i] = age[i-1]+1
        use = ticks % HORIZON == offset
        result[use] = age[(ticks[use]-offset)//HORIZON]
    return result


def load_groups(args, audit):
    receipt = args.features/"feature-provenance.json"
    cache = args.features/"frozen-train-features.pt"
    require(sha(cache) == FEATURE_CACHE and sha(receipt) == FEATURE_PROVENANCE, "Frozen visual feature receipt changed")
    prior = json.loads(receipt.read_bytes())
    require(prior["parent_sha256"] == PARENT and prior["source_bank_sha256"] == [HUMAN_INDEX, SECOND_BANK] and
            prior["role"] == "train" and prior["features_sha256"] == FEATURE_CACHE,
            "Frozen features are not original TRAIN-only Stage 1 cameras")
    raw = torch.load(cache, map_location="cpu", weights_only=True)
    by_author = {row["author"]: row for row in raw}
    glyphs = {row["source_id"]: row["letty_witness"]["tick"] for row in audit["human_training_authors"]
              if row["letty_witness"]}
    sources = []
    for study, root, key in ((args.bank, args.bank_archive, HUMAN_INDEX), (args.second_bank, args.second_bank, SECOND_BANK)):
        sources.extend(training_stages(study, root, key, stage_number=1, optimizer_cap=False))
    require(tuple(sorted(s.source_id for s in sources)) == AUTHOR_IDS and set(by_author) == {s.author for s in sources},
            "The exact eight TRAIN source authors differ from the feature cache")
    rows = []
    for native in sorted(sources, key=lambda s: s.source_id):
        cached = by_author[native.author]
        ticks = native.native_tick
        labels = native.actions[:, 0]
        require(np.array_equal(cached["ticks"].numpy(), ticks) and np.array_equal(cached["labels"].numpy(), native.actions[:, :2]),
                "Original exact clocks/actions differ from feature cache")
        j = np.flatnonzero(np.diff(ticks) == HORIZON)+1
        chosen, previous = labels[j], labels[j-1]
        require(np.array_equal(direction(native.replay_words[ticks[j]-HORIZON]), previous) and
                np.array_equal(direction(native.replay_words[ticks[j]]), chosen), "Teacher uses an unsigned prior or next direction")
        age = exact_ages(native.replay_words, ticks[j]-HORIZON)
        rows.append(dict(source_id=native.source_id, author=native.author, ticks=ticks[j], letty=glyphs.get(native.source_id),
                         features=cached["features"][j], base=cached["logits"][j, :9], chosen=torch.from_numpy(chosen),
                         previous=torch.from_numpy(previous), ages=torch.from_numpy(age), export_probe=native.images[j[:18]]))
    require(len(raw) == len(rows) == 8 and sum(prior["author_sizes"].values()) == prior["actual_train_decisions"],
            "The frozen feature cohort is incomplete")
    return rows


def scalar_forward(model, features, base, previous, ages):
    return model(features, base, previous)


def exact_mass(prob, previous):
    stay = prob.gather(-1, previous[..., None]).squeeze(-1)
    neutral = prob[..., NEUTRAL]
    was_neutral = previous == NEUTRAL
    zero = torch.zeros_like(stay)
    return torch.stack((stay, torch.where(was_neutral, zero, neutral),
                        torch.where(was_neutral, 1-stay, zero),
                        torch.where(was_neutral, zero, 1-stay-neutral)), dim=-1)


def fit(groups, variant):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = AsymmetricHead() if variant == "asymmetric" else DirectionSwitchHead(hold_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02)
    diagnostics = []
    for step in range(1, UPDATES+1):
        samples = []
        for row in groups:
            j = torch.randint(len(row["chosen"]), (PER_TRAIN_AUTHOR,), generator=rng)
            samples.append([row[key][j] for key in ("features", "base", "chosen", "previous", "ages")])
        x, base, y, previous, ages = (torch.stack(col) for col in zip(*samples, strict=True))
        flatten = model if variant == "asymmetric" else lambda *args: scalar_forward(model, *args)
        lp = flatten(x.flatten(0, 1), base.flatten(0, 1), previous.flatten(), ages.flatten()).reshape(*y.shape, 9)
        ce = -lp.gather(2, y[:, :, None]).mean()
        pred = exact_mass(lp.exp(), previous)
        actual = exact_mass(F.one_hot(y, 9).float(), previous)
        mass = (pred.mean(1)-actual.mean(1)).square().mean()
        loss = ce + MASS_WEIGHT*mass
        require(bool(torch.isfinite(loss)), "Learned movement optimization became nonfinite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            diagnostics.append(dict(step=step, teacher_nll=float(ce.detach()), transition_mass_error=float(mass.detach())))
    return model.eval(), diagnostics


def phase_masks(ticks, letty):
    yield "whole_stage1", np.ones(len(ticks), dtype=bool)
    yield "before_tick2000", (ticks >= 20) & (ticks < 2000)
    if letty is not None:
        yield "first_384_from_confirmed_letty", (ticks >= letty+4) & (ticks < letty+384)


def teacher_metrics(row, models):
    x, base, previous, ages, target = (row[key] for key in ("features", "base", "previous", "ages", "chosen"))
    lp = {name: fn(x, base, previous, ages) for name, fn in models.items()}
    result = {}
    for phase, use in phase_masks(row["ticks"], row["letty"]):
        if not use.any():
            continue
        change = target[use] != previous[use]
        neutral = target[use] == NEUTRAL
        panel = dict(rows=int(use.sum()), true_switch=float(change.float().mean()), true_neutral=float(neutral.float().mean()))
        for label, logits in lp.items():
            prob = logits[use].exp()
            chosen = logits[use].gather(1, target[use, None])[:, 0]
            switch = 1-prob.gather(1, previous[use, None])[:, 0]
            neutral_prob = prob[:, NEUTRAL]
            panel[label] = dict(nll=float(-chosen.mean()), switch=float(switch.mean()),
                                neutral=float(neutral_prob.mean()), switch_brier=float((switch-change.float()).square().mean()),
                                neutral_brier=float((neutral_prob-neutral.float()).square().mean()),
                                transition_groups=exact_mass(prob, previous[use]).mean(0).tolist())
        result[phase] = panel
    return result


def transition_probabilities(model, x, base, age_dependent):
    if model is None:
        return base.softmax(1).numpy()[:, None, None, :]
    ages = MAX_AGE if age_dependent else 1
    template_age = torch.arange(1, ages+1).repeat(9)
    template_previous = torch.arange(9).repeat_interleave(ages)
    result = []
    for f, row in zip(x.split(32), base.split(32), strict=True):
        times = len(template_age)
        lp = model(f.repeat_interleave(times, 0), row.repeat_interleave(times, 0),
                   template_previous.repeat(len(f)), template_age.repeat(len(f)))
        torch.testing.assert_close(lp.logsumexp(1), torch.zeros(len(lp)), atol=2e-6, rtol=0)
        result.append(lp.exp().reshape(len(f), 9, ages, 9).numpy())
    return np.concatenate(result)


def own_history(probabilities, ticks, letty, uniform, actual):
    n, direction_count, ages, _ = probabilities.shape
    resets = np.r_[True, np.diff(ticks) != HORIZON]
    prior = np.full(REPLAY_REPLICATES, NEUTRAL)
    age = np.ones(REPLAY_REPLICATES, dtype=np.int64)
    sampled = np.zeros((n, REPLAY_REPLICATES), dtype=np.int64)
    for i, table in enumerate(probabilities):
        if resets[i]:
            prior.fill(NEUTRAL)
            age.fill(1)
        p = table[prior if direction_count == 9 else 0, np.minimum(age, ages)-1]
        cumulative = np.cumsum(p, axis=-1)
        picked = np.minimum(8, (uniform[i,:,None] > cumulative).sum(1))
        sampled[i] = picked
        age = np.where(picked == prior, age+1, 1)
        prior = picked
    changes = np.r_[np.zeros((1, REPLAY_REPLICATES), dtype=bool), sampled[1:] != sampled[:-1]]
    actual_changes = np.r_[False, actual[1:] != actual[:-1]]
    result = {}
    for phase, use in phase_masks(ticks, letty):
        eligible = use & ~resets
        if eligible.any():
            result[phase] = dict(
                exact_contiguous_pairs=int(eligible.sum()), replicates=REPLAY_REPLICATES,
                sampled_switch=float(changes[eligible].mean()), sampled_neutral=float((sampled[eligible] == NEUTRAL).mean()),
                actual_switch=float(actual_changes[eligible].mean()), actual_neutral=float((actual[eligible] == NEUTRAL).mean()),
                sequence_restarts=int(resets.sum()),
            )
    return result


def draw_comparison(x, base, ticks, letty, actual, identity, models):
    uniforms = np.random.default_rng(SEED+identity).random((len(ticks), REPLAY_REPLICATES))
    return {name: own_history(transition_probabilities(model, x, base, uses_age), ticks, letty, uniforms, actual)
            for name, (model, uses_age) in models.items()}


def evaluate(groups):
    folds = []
    for row in groups:
        remaining = [other for other in groups if other is not row]
        scalar, scalar_fit = fit(remaining, "scalar")
        learned, learned_fit = fit(remaining, "asymmetric")
        scalar_fn = lambda *args: scalar_forward(scalar, *args)
        readouts = dict(parent=lambda a,b,c,d: b.log_softmax(1), scalar=scalar_fn, asymmetric=learned)
        with torch.inference_mode():
            teacher = teacher_metrics(row, readouts)
            own = draw_comparison(row["features"], row["base"], row["ticks"], row["letty"], row["chosen"].numpy(),
                                  row["source_id"], dict(parent=(None, False), scalar=(scalar_fn, False), asymmetric=(learned, True)))
        result = dict(author=row["author"], source_id=row["source_id"], rows=len(row["ticks"]),
                      training_author_ids=[other["source_id"] for other in remaining], teacher=teacher, own_history=own,
                      fit_diagnostics=dict(scalar=scalar_fit, asymmetric=learned_fit))
        print(json.dumps(dict(author=row["author"], whole_teacher=teacher["whole_stage1"],
                              early_own={name: p.get("before_tick2000") for name,p in own.items()})), flush=True)
        folds.append(result)
    return folds


def archive_parity(model, parent, frames):
    images = torch.from_numpy(frames).float()/255
    previous = torch.arange(len(images)) % 9
    with torch.inference_mode():
        x = hidden(parent, images)
        logits = parent(images)[0]
        native = model(images, previous)[0]
        decoded = model.head(previous, x, logits)
        torch.testing.assert_close(decoded, native, atol=3e-5, rtol=0)


def shadow_parent(wave, model, learned, scalar, archived, audit):
    require(sha(wave/"protocol.json") == WAVE, "Real TRAIN shadow roster differs")
    lanes = json.loads((wave/"protocol.json").read_bytes())["lanes"]
    require(tuple(sorted(r["seed"] for r in lanes)) == SEEDS and all(r["role"] == "train" for r in lanes), "Wrong shadow TRAIN sources")
    source = {r["seed"]: r for r in audit["original_training_credits"]}
    last = list(model.camera.policy.children())[-1]
    reports = []
    for lane in lanes:
        trace, states, words, proof, receipt = physical_trace(wave,lane)
        seed = lane["seed"]
        require(receipt == source[seed]["source_transfer_sha256"], "New shadow is not the audited original camera source")
        frames, ticks = trace["frames"], states["tick"]
        witness = source[seed]["letty_witness"]
        letty = witness["tick"] if witness else None
        prior = np.r_[frames[:1],frames[:-1]]
        with torch.inference_mode():
            x = torch.cat([hidden(model, frame_pairs(frames[i:i+128],prior[i:i+128])) for i in range(0,len(ticks),128)])
            base = last(x)[:, :9]
            indices = np.flatnonzero(np.r_[False,np.diff(ticks) == HORIZON])
            indices = np.array([i for i in indices if all(int(ticks[i])+d in words for d in range(1,5))])
            labels = direction(np.array([words[int(ticks[i])+1] for i in indices]))
            outcomes = draw_comparison(x[indices], base[indices], ticks[indices], letty, labels, seed,
                                       dict(parent=(None, False), scalar_refit=(lambda *a:scalar_forward(scalar,*a),False),
                                            scalar_archived=(lambda f,b,p,a:archived.head(p,f,b),False),
                                            asymmetric=(learned, True)))
        report = dict(seed=seed, role="train", source_transfer_sha256=receipt, actual_camera_count=len(ticks),
                      controlled_first_word_decisions=len(indices), glyph_letty_tick=letty,
                      original_stage1_native_ticks=proof["stage1_native_ticks"], outcomes=outcomes)
        reports.append(report)
    return reports


def export(frozen, head, real_probe, artifact):
    wrapper = NativeHead(frozen, head).eval()
    probe = torch.from_numpy(real_probe).float()/255
    previous = torch.arange(len(probe), dtype=torch.long) % 9
    age = torch.arange(1,len(probe)+1,dtype=torch.long)
    with torch.inference_mode():
        torch.jit.trace(wrapper, (probe[:2],previous[:2],age[:2])).save(str(artifact))
        reloaded = torch.jit.load(str(artifact)).eval()
        original, expected, observed = frozen(probe), wrapper(probe,previous,age), reloaded(probe,previous,age)
        for p, q, r in zip(original[1:], expected[1:], observed[1:], strict=True):
            require(torch.equal(p,q) and torch.equal(q,r), "Frozen Focus, Shoot, Bomb or value outputs changed")
        torch.testing.assert_close(expected[0],observed[0],atol=2e-6,rtol=0)
        torch.testing.assert_close(observed[0].logsumexp(1),torch.zeros(len(probe)),atol=2e-6,rtol=0)
        initial = NativeHead(frozen, AsymmetricHead().eval()).eval()(probe,previous,age)[0]
        torch.testing.assert_close(initial, original[0].log_softmax(1), atol=2e-6, rtol=0)
    return dict(sha256=sha(artifact), real_original_parity_frames=len(probe),
                force_previous_directions=sorted(set(previous.tolist())),
                max_eager_to_script_movement_error=float((observed[0]-expected[0]).abs().max()),
                bit_identical_original_heads=["Focus","Shoot","Bomb","value"])


def macro(folds):
    by_region = {}
    for region in ("whole_stage1","before_tick2000","first_384_from_confirmed_letty"):
        observed = [fold for fold in folds if region in fold["teacher"]]
        products = {}
        for name in ("parent","scalar","asymmetric"):
            teacher = [r["teacher"][region][name] for r in observed]
            own = [r["own_history"][name][region] for r in observed if region in r["own_history"][name]]
            products[name] = dict(teacher_nll=float(np.mean([r["nll"] for r in teacher])),
                                  teacher_switch_brier=float(np.mean([r["switch_brier"] for r in teacher])),
                                  own_history_switch=float(np.mean([r["sampled_switch"] for r in own])),
                                  own_history_neutral=float(np.mean([r["sampled_neutral"] for r in own])),
                                  actual_switch=float(np.mean([r["actual_switch"] for r in own])),
                                  actual_neutral=float(np.mean([r["actual_neutral"] for r in own])),
                                  own_history_abs_switch_calibration=float(np.mean([abs(r["sampled_switch"]-r["actual_switch"]) for r in own])),
                                  own_history_abs_neutral_calibration=float(np.mean([abs(r["sampled_neutral"]-r["actual_neutral"]) for r in own])))
        by_region[region] = dict(author_count=len(observed), condition=products,
                                 challenger_teacher_nll_wins={name:sum(r["teacher"][region]["asymmetric"]["nll"]<r["teacher"][region][name]["nll"] for r in observed)
                                                               for name in ("parent","scalar")})
    return by_region


def run(args):
    require((sha(args.parent),sha(args.archived_scalar),sha(args.audit)) == (PARENT,ARCHIVED_SCALAR,DWELL_AUDIT),
            "Frozen original actor, archival scalar or signed diagnostic changed")
    args.output.mkdir()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    audit = json.loads(args.audit.read_bytes())
    groups = load_groups(args,audit)
    protocol = dict(role="train diagnostic", held_originals_opened=0, parent_sha256=PARENT,
                    archived_scalar_sha256=ARCHIVED_SCALAR, code_sha256=sha(Path(__file__)), source_indexes=[HUMAN_INDEX,SECOND_BANK],
                    feature_cache_sha256=FEATURE_CACHE, human_decisions=sum(len(r["ticks"]) for r in groups),
                    source_authors=[dict(source_id=r["source_id"],author=r["author"],windows=len(r["ticks"])) for r in groups],
                    updates_per_fit=UPDATES, draws_per_author=PER_TRAIN_AUTHOR, transition_mass_weight=MASS_WEIGHT,
                    architecture="Separate learned mass for stay, moving to neutral, neutral to moving and turn-to-another-move. Learn alternatives within each moving destination category.",
                    control="Same-author, same-update scalar hold-only head and fixed original actor. Previous released scalar included on real TRAIN shadow only.",
                    pure_policy_inputs="Physical current grayscale and four-tick diff, previous own drawn direction (initial neutral), run age in four-tick decisions (initial one). No native level timing or game memory.",
                    native_replay_teacher="Adjacent exact archived camera decisions. Previous direction and run age restored from authentic original native replay words at fixed four-tick cadence.",
                    exact_group_mass="Categorical likelihood normalizes feasible transitions, then distributes move exits among learned alternatives. Per-author mean predicted and empirical masses receive the same calibration penalty for both models.",
                    purpose="No deployment. Multiple draws on fixed original cameras are teacher and free-history calibration, not closed-loop real-game outcomes.")
    write(args.output/"protocol.json",protocol)
    print(json.dumps(protocol),flush=True)
    folds = evaluate(groups)
    learned, refined = fit(groups,"asymmetric")
    scalar, scalar_fit = fit(groups,"scalar")
    parent = torch.jit.load(str(args.parent)).eval()
    archived = torch.jit.load(str(args.archived_scalar)).eval()
    probe = np.concatenate([r["export_probe"][:3] for r in groups])
    archive_parity(archived,parent,probe)
    candidate = export(parent,learned,probe,args.output/"policy-shadow.ts")
    native = shadow_parent(args.wave,parent,learned,scalar,archived,audit)
    result = dict(protocol_sha256=sha(args.output/"protocol.json"), role="train diagnostic",
                  cross_validation=folds, macro=macro(folds), candidate=candidate,
                  final_fit_diagnostics=dict(asymmetric=refined, scalar_refit=scalar_fit),
                  native_train_shadows=native, original_games_started=0, native_checkpoint_promotion=False,
                  wall_seconds=time.monotonic()-started)
    write(args.output/"report.json",result)
    print(json.dumps(dict(macro=result["macro"], candidate=candidate),indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wave","parent","archived-scalar","audit","features","bank","bank-archive","second-bank","output"):
        parser.add_argument("--"+name,required=True,type=Path)
    run(parser.parse_args())
