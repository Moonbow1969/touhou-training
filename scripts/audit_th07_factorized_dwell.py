"""Audit matched TRAIN camera control and original human replay dwell in TH07."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_th07_normal_letty_reach import features, load, match, related
from scripts.audit_th07_movement_fire import HUMAN_INDEX
from scripts.fit_th07_stage1_movement_head import hidden
from scripts.th07_retail_bank import direction, training_stages
from scripts.th07_retail_fragment_intake import PARENT, camera_rows, digest_camera, frame_pairs, require, sha, slot_words, table


CANDIDATE = "9f8323beaefa53ffe8a7f2f862678517676e91e2287a40e25006373e603b2c1c"
WAVE = "070cb13033f4614465d482b3ade7a4ac6091e7a2317a1710fcf98f660bcf4b37"
SECOND_BANK = "cc8a2b41603bc7a60544ea69bd494b0ad72ef9b3f26d4e71708cf6f66b008b32"
TEMPLATE_RECEIPT = "6e0d514cf234af25f6d6d1d3e8472fe8c63b86846370e37cc48668419c851c98"
AUTHOR_IDS = (1, 2, 3, 9, 11, 12, 13, 14)
SEEDS = tuple(range(21770602, 21770608))
NEUTRAL = 4
RELATIVE_TICKS = 384
DWELL_BINS = ((4, 4), (8, 12), (16, 28), (32, None))


def glyph(frames, ticks, templates):
    scores = match(features(frames), templates)
    hits = related(scores, ticks)
    if not len(hits):
        return None
    j = int(hits[0])
    return dict(tick=int(ticks[j]), three_contiguous_witnesses=[
        dict(tick=int(ticks[i]), score=float(scores[i]), gray_sha256=digest_camera(frames[i]))
        for i in range(j, j+3)
    ])


def periods(ticks, previous_ticks, witness):
    yield "whole_stage1", np.ones(len(ticks), dtype=bool)
    yield "before_tick2000", (previous_ticks >= 16) & (ticks < 2000)
    yield "from_tick4000", previous_ticks >= 4000
    if witness:
        tick = witness["tick"]
        yield "first_384_from_confirmed_letty", (previous_ticks >= tick) & (ticks < tick + RELATIVE_TICKS)


def totals(x):
    return {k: float(v.sum()) for k, v in x.items()}


def probabilities(a, b, focus):
    p, q = a[:, NEUTRAL], b[:, NEUTRAL]
    movement_same = (a*b).sum(1) - p*q
    return dict(rows=len(b), counts=totals(dict(
        neutral=q, focus=focus, neutral_to_move=p*(1-q), move_to_neutral=(1-p)*q,
        move_to_other_move=(1-p)*(1-q)-movement_same,
        any_change=1-(a*b).sum(1), previously_neutral=p, previously_moving=1-p,
        map_change=a.argmax(1) != b.argmax(1),
    )))


def native_actions(previous, current, stable=False):
    a, b = direction(previous), direction(current)
    if stable:
        use = (a == a[:, :1]).all(1) & (b == b[:, :1]).all(1)
        a, b, current = a[use], b[use], current[use]
    a, b = a[:, 0], b[:, 0]
    p, q = a == NEUTRAL, b == NEUTRAL
    return dict(rows=len(b), counts=totals(dict(
        neutral=q, focus=(current[:, 0] & 4) != 0, neutral_to_move=p & ~q, move_to_neutral=~p & q,
        move_to_other_move=~p & ~q & (a != b), any_change=a != b, previously_neutral=p, previously_moving=~p,
        focus_native_slots=((current & 4) != 0).sum(1),
        neutral_native_slots=(direction(current) == NEUTRAL).sum(1),
    )))


def describe_rates(row):
    count = row["counts"]
    n = row["rows"]
    if not n:
        return {}
    per_pair = ("neutral", "focus", "any_change", "map_change")
    out = {k: count[k]/n for k in per_pair if k in count}
    for name, previous in (("neutral_to_move", "previously_neutral"), ("move_to_neutral", "previously_moving"),
                           ("move_to_other_move", "previously_moving")):
        out[name] = count[name]/count[previous] if count[previous] else None
        out[name+"_per_pair"] = count[name]/n
    for key in ("focus_native_slots", "neutral_native_slots"):
        if key in count:
            out[key] = count[key]/(4*n)
    return out


def aggregate(rows):
    report = {}
    for phase in sorted({k for r in rows for k in r["phases"]}):
        per_source = [r["phases"][phase] for r in rows if phase in r["phases"]]
        report[phase] = {}
        for metric in per_source[0]:
            group = [r[metric] for r in per_source if r[metric]["rows"]]
            if not group:
                continue
            group_summary = [describe_rates(r) for r in group]
            pooled = dict(rows=sum(r["rows"] for r in group),
                          counts={k: sum(r["counts"][k] for r in group) for k in group[0]["counts"]})
            macro = {}
            for field in group_summary[0]:
                m = [entry[field] for entry in group_summary if entry[field] is not None]
                macro[field] = float(np.mean(m)) if m else None
            report[phase][metric] = dict(sources=len(group), **pooled, pooled_rates=describe_rates(pooled), source_macro_rates=macro)
    return report


def run_ages(ticks, sampled):
    """Mark run age only after the first on-clock direction change is observed."""
    age = np.zeros(len(ticks), dtype=int)
    for i in range(1, len(ticks)):
        if ticks[i]-ticks[i-1] == 4 and min(sampled[i-1], sampled[i]) >= 0:
            if sampled[i] != sampled[i-1]:
                age[i] = 4
            elif age[i-1] > 0:
                age[i] = age[i-1]+4
    return age


def dwell_hazards(before, current, age, models=None):
    sections = {}
    for kind, filter_ in (("neutral", before == NEUTRAL), ("moving", before != NEUTRAL)):
        for lo, hi in DWELL_BINS:
            indexes = np.flatnonzero(filter_ & (age >= lo) & ((age <= hi) if hi is not None else True))
            if not len(indexes):
                continue
            key = f"{kind}_{lo}-{hi}" if hi is not None else f"{kind}_{lo}+"
            event = current[indexes] != before[indexes]
            row = dict(exposure=len(indexes), native_switches=int(event.sum()))
            if models is not None:
                for name, model in models.items():
                    row[name+"_expected_switches_given_native_prior"] = float((1-model[indexes, before[indexes]]).sum())
            sections[key] = row
    return sections


def combine_dwell(rows):
    report = {}
    for case in rows:
        for phase, sections in case["dwell_hazards"].items():
            by_phase = report.setdefault(phase,{})
            for key, raw in sections.items():
                row = by_phase.setdefault(key, {k: 0 for k in raw})
                for field, value in raw.items():
                    row[field] += value
    return report


def native_replay(source, templates):
    tick = source.native_tick
    j = np.flatnonzero(np.diff(tick) == 4) + 1
    words = source.replay_words[tick[:, None] + np.arange(4)]
    witness = glyph(source.images[:, 0], tick, templates)
    phases = {name: dict(native_signed_first_word=native_actions(words[j[mask]-1], words[j[mask]]),
                         native_stable_all_four=native_actions(words[j[mask]-1], words[j[mask]], stable=True))
              for name, mask in periods(tick[j], tick[j-1], witness)}
    first_direction = direction(words[:, 0])
    age = run_ages(tick, first_direction)
    dwell = {name: dwell_hazards(first_direction[j[mask]-1], first_direction[j[mask]], age[j[mask]-1])
             for name, mask in periods(tick[j], tick[j-1], witness)}
    return dict(source_id=source.source_id, author=source.author, role="train", consecutive_decision_pairs=len(j),
                missing_decision_clock_pairs=int(len(tick)-1-len(j)), letty_witness=witness, phases=phases, dwell_hazards=dwell)


def shared_probabilities(parent, candidate, trace):
    before, after = [], []
    frames = trace["frames"]
    prev = np.concatenate((frames[:1], frames[:-1]))
    old_head, new_head = (list(model.camera.policy.children())[-1] for model in (parent, candidate))
    parity, recorded = 0., 0.
    with torch.inference_mode():
        for start in range(0, len(frames), 128):
            stop = min(len(frames), start+128)
            camera = frame_pairs(frames[start:stop], prev[start:stop])
            z = hidden(parent, camera)
            old, new = old_head(z), new_head(z)
            require(old.shape[1] >= 15 and torch.equal(old[:, 11:], new[:, 11:]),
                    "Candidate changed a frozen action logit or critic parameter")
            if start == 0 or stop == len(frames):
                for own, actor in ((old, parent), (new, candidate)):
                    native = torch.cat(actor(camera)[:2], dim=1)
                    parity = max(parity, float((own[:, :11]-native).abs().max()))
            action = torch.from_numpy(trace["action"][start:stop].astype(np.int64))
            logits = (old[:, :9], old[:, 9:11], old[:, 11:13], old[:, 13:15])
            logp = torch.stack([head.log_softmax(1).gather(1, action[:, j:j+1])[:, 0]
                                for j, head in enumerate(logits)], dim=1)
            recorded = max(recorded, float(np.abs(logp.numpy()-trace["logp"][start:stop]).max()))
            for target, score in ((before, old), (after, new)):
                target.append(torch.cat((score[:, :9].double().softmax(1), score[:, 9:11].double().softmax(1)[:, 1:2]), 1).numpy())
    require(parity < 3e-5 and recorded <= 8e-4, "Direct original policy execution or camera-logp parity failed")
    return np.concatenate(before), np.concatenate(after), parity, recorded


def physical_trace(wave, lane):
    seed = lane["seed"]
    folder = wave / "raw" / f"{seed}-parent"
    receipt = folder / "source-transfer.json"
    stamp = load(receipt)
    require(stamp["protocol_sha256"] == WAVE and all(stamp[k] == lane[k] for k in ("seed", "arm", "host")),
            "Original TRAIN archive and registration differ")
    for name in ("disposition.json", "verified.json", "policy-trace.npz", "native-input.csv", "controls.csv",
                 "applied.csv", "record-stage1.bin"):
        require(sha(folder / name) == stamp["member_sha256"][name], "Original TRAIN archive member changed")
    proof = load(folder / "verified.json")
    require(all(proof[k] == lane[k] for k in ("seed", "role", "sha256", "arm")) and proof["passed"]
            and proof["native_rank"] == 1 and proof["actual_bombs"] >= 0 and not proof["stage2"],
            "Camera is not from an admitted original Normal Stage 1 training credit")
    native, controls, applied = (table(folder / name) for name in ("native-input.csv", "controls.csv", "applied.csv"))
    live, words = slot_words(folder, native, "game_start")
    require(np.all(live["stage"] == 1) and np.all(live["shot"] == 0) and not np.any(live["continues"]),
            "Original live camera chronology left Normal Reimu A Stage 1")
    with np.load(folder / "policy-trace.npz", allow_pickle=False) as file:
        trace = {key: file[key] for key in ("frames", "action", "logp", "native_tick", "camera_ns")}
    states = camera_rows(native, controls, applied, trace)
    return trace, states, words[1], proof, sha(receipt)


def physical_credit(wave, lane, parent, candidate, templates):
    seed = lane["seed"]
    trace, states, words, proof, receipt = physical_trace(wave, lane)
    tick = states["tick"]
    witness = glyph(trace["frames"], tick, templates)
    if witness:
        state = states[tick == witness["tick"]][0]
        witness.update(native_spares=int(state["lives"]), native_bombs=int(state["bombs"]))
    parent_prob, candidate_prob, parity, recorded = shared_probabilities(parent, candidate, trace)
    # Both policy tensors contain a correctly timed predecessor. A two-row chain would leave t-8 unverified.
    j = np.flatnonzero((np.diff(tick[:-1]) == 4) & (np.diff(tick[1:]) == 4)) + 2
    j = np.array([i for i in j if all(k in words for k in range(int(tick[i])-3, int(tick[i])+5))], dtype=np.int64)
    native_four = {int(tick[i]): np.array([words[int(tick[i])+d] for d in range(1, 5)]) for i in range(len(tick))
                   if all(k in words for k in range(int(tick[i])+1, int(tick[i])+5))}
    first_direction = np.full(len(tick), -1)
    has_native = np.array([i for i, t in enumerate(tick) if int(t) in native_four], dtype=np.int64)
    first_direction[has_native] = direction(np.array([native_four[int(tick[i])][0] for i in has_native]))
    age = run_ages(tick, first_direction)
    phases, dwell = {}, {}
    for name, group in periods(tick[j], tick[j-1], witness):
        selected = j[group]
        if not len(selected):
            continue
        phases[name] = {label: probabilities(p[selected-1, :9], p[selected, :9], p[selected, 9])
                        for label, p in (("parent", parent_prob), ("factorized", candidate_prob))}
        first = np.stack([native_four[int(tick[i-1])] for i in selected])
        current = np.stack([native_four[int(tick[i])] for i in selected])
        phases[name].update(native_signed_first_word=native_actions(first, current),
                            native_stable_all_four=native_actions(first, current, stable=True))
        dwell[name] = dwell_hazards(first_direction[selected-1], first_direction[selected], age[selected-1],
                                   {"parent": parent_prob[selected,:9], "factorized": candidate_prob[selected,:9]})
    return dict(seed=seed, role="train", source_transfer_sha256=receipt, native_archive=proof["archive"]["journal_sha256"],
                camera_count=len(tick), exact_contiguous_decision_pairs=len(j), letty_witness=witness, phases=phases,
                dwell_hazards=dwell, final_stage1_tick=proof["stage1_native_ticks"], max_folded_movement_focus_error=parity,
                max_recorded_parent_logp_error=recorded)


def run(args):
    require((sha(args.parent), sha(args.candidate), sha(args.wave/"protocol.json")) == (PARENT, CANDIDATE, WAVE),
            "The factorized shadow, frozen parent or original TRAIN roster changed")
    lanes = load(args.wave/"protocol.json")["lanes"]
    require(tuple(sorted(row["seed"] for row in lanes)) == SEEDS and
            all(row["role"] == "train" and row["arm"] == "parent" and row["sha256"] == PARENT for row in lanes),
            "This replay audit is scoped to the six enrolled TRAIN originals")
    calibration = args.visual/"camera-template-calibration.json"
    template = args.visual/"original-letty-camera-template.npz"
    require(sha(calibration) == TEMPLATE_RECEIPT and load(calibration)["template_sha256"] == sha(template),
            "The original camera's calibrated Letty reference changed")
    with np.load(template, allow_pickle=False) as file:
        templates = file["name"], file["tail"]
    torch.set_num_threads(2)
    parent, candidate = (torch.jit.load(str(path), map_location="cpu").eval() for path in (args.parent, args.candidate))
    parent_params, candidate_params = dict(parent.named_parameters()), dict(candidate.named_parameters())
    require(parent_params.keys() == candidate_params.keys(), "Shared frozen actor schemas differ")
    for name, original in parent_params.items():
        use = slice(11, None) if name in ("camera.policy.7.weight", "camera.policy.7.bias") else slice(None)
        require(torch.equal(original[use], candidate_params[name][use]), "Side effects beyond movement and Focus")
    originals = [physical_credit(args.wave, lane, parent, candidate, templates) for lane in lanes]
    sources = []
    for study, archive, key in ((args.bank, args.bank_archive, HUMAN_INDEX), (args.second_bank, args.second_bank, SECOND_BANK)):
        sources.extend(training_stages(study, archive, key, stage_number=1, optimizer_cap=False))
    require(tuple(sorted(s.source_id for s in sources)) == AUTHOR_IDS and len(set(s.author for s in sources)) == len(AUTHOR_IDS),
            "The eight-author human TRAIN roster changed")
    humans = [native_replay(source, templates) for source in sorted(sources, key=lambda x: x.source_id)]
    result = dict(role="train shadow diagnostic", original_registration_sha256=WAVE, parent_sha256=PARENT,
                  factorized_sha256=CANDIDATE, human_training_index_sha256=[HUMAN_INDEX, SECOND_BANK],
                  visual_template_receipt_sha256=TEMPLATE_RECEIPT, original_training_credits=originals,
                  original_training_credits_summary=aggregate(originals), human_training_authors=humans,
                  human_training_authors_summary=aggregate(humans),
                  original_credits_dwell_hazards=combine_dwell(originals), human_authors_dwell_hazards=combine_dwell(humans),
                  measured_dwell="Four-tick native first-word decisions; risk clock starts only at independently observed direction change.",
                  action_estimate="1 minus adjacent movement probability dot product assuming independent draws on fixed parent cameras",
                  neutral_index=NEUTRAL, native_clock_samples_per_full_control_window=4,
                  native_label_scope="First physically consumed word and separate same-direction four-slot sensitivity. Gaps and incomplete windows omitted.",
                  constant_neutral_reference=dict(neutral=1, any_change=0), checkpoint_exports=0)
    with args.output.open("x", encoding="utf-8", newline="\n") as outfile:
        outfile.write(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: {m: (r["rows"], r["pooled_rates"]) for m, r in v.items()}
                      for k, v in result["original_training_credits_summary"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("wave", "parent", "candidate", "visual", "bank", "bank-archive", "second-bank", "output"):
        parser.add_argument("--"+arg, required=True, type=Path)
    run(parser.parse_args())
