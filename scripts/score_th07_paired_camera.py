"""Score same-pass ordinary and ordinal-fenced TH07 camera observations."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch

from scripts.th07_retail_bank import read_json, training_stages
from scripts.th07_retail_fragment_intake import FRAME, GAME, PARENT, require, sha


SCHEMA = "th07-paired-camera-train-v1"
REPLAY = "same_original_replay"
ORDINARY = "ordinary_game_start"
GRAY = 112 * 96
FULL = GRAY + 3 * 16 * 64
MASK = 247
STEP = 4
META = struct.Struct("<16I3Q")
SLOT = META.size + FULL
EXPECTED_HEADS = (9, 2, 2, 2, 1)
RAW = ("registration.json", "calibration.json", "decisions.ndjson", "ordinary-camera.bin", "fenced-slots.bin", "native-words.npy")


def load(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def words_from_native(path):
    rows = np.load(path, allow_pickle=False)
    require(rows.ndim == 2 and rows.shape[1] == 2 and rows.dtype.kind in "iu" and
            np.all(rows[:, 0] >= 0) and np.all(rows[1:, 0] > rows[:-1, 0]) and
            np.all((0 <= rows[:, 1]) & (rows[:, 1] <= 0xffff)), "Malformed native source words or chronology")
    return {int(t): int(word) & MASK for t, word in rows}


def tape(path, record_bytes):
    size = path.stat().st_size
    require(size % record_bytes == 0, "Unsealed image tape width")
    if size == 0:
        return np.empty((0, record_bytes), np.uint8)
    return np.memmap(path, mode="r", dtype=np.uint8, shape=(size // record_bytes, record_bytes))


def slot_camera(raw, receipt, words):
    require(len(raw) == SLOT, "Original fenced slot changed extent")
    meta = META.unpack_from(raw)
    before, after = meta[4:9], meta[9:14]
    t = receipt["native_tick"]
    if meta[:2] != (receipt["target_ordinal"], t):
        return None, "another_ordinal_or_tick"
    if not (before[4] and after[4] and before[1] == after[1] == 1 and t - 2 <= before[0] <= after[0] <= t):
        return None, "unverified_native_clock_or_age"
    published = receipt.get("slot_published_ns")
    if published is None:
        return None, "unproven_publication_deadline"
    if not (0 < meta[16] <= meta[17] <= meta[18] <= published <= receipt["action_deadline_guest_monotonic_ns"]):
        return None, "unavailable_at_original_action_deadline"
    for native_tick, _, current, previous, _ in (before, after):
        require(words.get(native_tick) == current & MASK and words.get(native_tick - 1) == previous & MASK,
                "Fenced camera bracket disagrees with actual original input readback")
    payload = raw[META.size:]
    fields = dict(render_request=meta[2], read_request=meta[3], native_ticks_at_read=[before[0], after[0]],
                  source_word=after[2], source_previous_word=after[3], source_age_ticks=t-after[0],
                  read_start_ns=meta[16], read_end_ns=meta[17], server_confirmed_ns=meta[18], fenced_camera_sha256=digest(payload))
    require(all(receipt.get(key) == value for key, value in fields.items()), "Fenced read receipt does not reproduce from original slot bytes")
    return np.frombuffer(payload, np.uint8, count=GRAY).reshape(FRAME), None


def open_capture(case, base, scope):
    path = (base / case["directory"]).resolve(strict=True)
    require(sha(path / "registration.json") == case["registration_sha256"] and sha(path / "seal.json") == case["seal_sha256"],
            "Original paired capture changed after registration or sealing")
    plan, seal = load(path / "registration.json"), load(path / "seal.json")
    role = plan["role"]
    deadline_kind = "same_native_tick_before_next_input" if scope == REPLAY else "ordinary_action_send"
    require(plan["schema"] == "th07-paired-camera-capture-v1" and plan["capture_scope"] == scope and
            role in (("train",) if scope == REPLAY else ("engineering", "train")) and
            plan["game_sha256"] == GAME and plan["parent_sha256"] == PARENT and plan["stage"] == 1 and
            plan["rank"] == 1 and plan["continues"] == 0 and plan["decision_tick_step"] == STEP and
            plan["deadline_kind"] == deadline_kind,
            "Wrong original, role, stage, difficulty or decision schedule")
    require(seal["qualified"] is True and seal["registration_sha256"] == case["registration_sha256"] and
            seal["capture_scope"] == scope and seal["role"] == role and seal["native_words_origin"] == "original-live-readback" and
            all(sha(path / name) == seal["artifacts_sha256"][name] for name in RAW), "Unbound original display witness or native records")
    calibration_path = path / "calibration.json"
    require(sha(calibration_path) == plan["calibration_sha256"], "Original ordinal calibration changed")
    calibration = load(calibration_path)
    bound = calibration["native_tick_ordinals"]
    require(calibration["schema"] == "th07-ordinal-calibration-v1" and type(calibration["qualified"]) is bool and
            (calibration["qualified"] or not bound) and
            calibration["stage"] == 1 and all(t >= 0 and ordinal >= 0 for t, ordinal in bound) and
            all(a[0] < b[0] and a[1] < b[1] for a, b in zip(bound[:-1], bound[1:], strict=True)),
            "Nonunique or unverified original ordinal registration")
    extent = plan["ordinary_extent_bytes"]
    require(extent in (GRAY, FULL), "Unrecognized original ordinary observation extent")
    raw_rows = [json.loads(row) for row in (path / "decisions.ndjson").read_bytes().splitlines()]
    ticks = [row["native_tick"] for row in raw_rows]
    deadlines = [row["action_deadline_guest_monotonic_ns"] for row in raw_rows]
    require(len(ticks) == seal["enrolled_decisions"] and ticks == list(range(plan["first_decision_tick"],
            seal["last_decision_tick"] + 1, STEP)) and ticks and deadlines[0] > 0 and
            all(a < b for a, b in zip(deadlines[:-1], deadlines[1:], strict=True)),
            "Missing, reused, unordered or changed original enrolled decision deadlines")
    ordinary, fenced = tape(path / "ordinary-camera.bin", extent), tape(path / "fenced-slots.bin", SLOT)
    for field, frames in (("ordinary_index", ordinary), ("fenced_slot_index", fenced)):
        occupied = [r[field] for r in raw_rows if r[field] is not None]
        require(occupied == list(range(len(frames))) and all(type(i) is int for i in occupied), "Unbound or reused original camera record")
    words = words_from_native(path / "native-words.npy")
    ordinal = dict(bound)
    images, reasons = {}, {}
    for row in raw_rows:
        t = row["native_tick"]
        require(row["stage"] == 1 and row["calibration_sha256"] == plan["calibration_sha256"] and
                row["target_ordinal"] == ordinal.get(t) and (row["native_word"] & MASK) == words.get(t) and
                (row["previous_native_word"] & MASK) == words.get(t-1), "Original clock, key history or registered target changed")
        first = None
        old_reason = "ordinary_camera_unavailable"
        if row["ordinary_index"] is not None:
            observed = ordinary[row["ordinary_index"]]
            require(digest(observed) == row["ordinary_camera_sha256"], "Ordinary original camera changed")
            if row["ordinary_native_ticks_at_read"] != [t, t]:
                old_reason = "ordinary_read_crossed_original_tick"
            elif not (0 < row["ordinary_capture_start_ns"] <= row["ordinary_capture_end_ns"]) or (
                    scope == ORDINARY and row["ordinary_capture_end_ns"] > row["action_deadline_guest_monotonic_ns"]):
                old_reason = "ordinary_capture_after_deadline"
            else:
                first = observed[:GRAY].reshape(FRAME)
                old_reason = None
        second, unavailable = None, None
        if row["target_ordinal"] is None:
            require(row["fenced_slot_index"] is None, "Unregistered display target has a proposed replacement")
            unavailable = "unmapped_native_ordinal"
        elif row["fenced_slot_index"] is None:
            unavailable = "not_committed_when_polled"
        else:
            second, unavailable = slot_camera(fenced[row["fenced_slot_index"]].tobytes(), row, words)
        require(type(row["available"]) is bool and row["available"] == (second is not None) and row.get("reason") == unavailable,
                "Reported display availability disagrees with the exact original deadline and slot")
        images[t] = (first, second)
        reasons[t] = old_reason or unavailable
    return plan, images, reasons, words


def pair_image(current, predecessor):
    return np.stack((current, np.abs(current.astype(np.int16) - predecessor).astype(np.uint8)))


def camera_pairs(enrolled, images, reasons, actual_words=None):
    matched, excluded, common_ticks = [], Counter(), []
    for value in enrolled:
        t = int(value)
        current = reasons.get(t, "no_observed_decision")
        prior = reasons.get(t-STEP, "no_exact_predecessor")
        reason = f"current/{current}" if current else f"predecessor/{prior}" if prior else None
        if reason is None and actual_words is not None and any(k not in actual_words for k in range(t+1, t+STEP+1)):
            reason = "next_original_labels_unobserved"
        if reason is not None:
            excluded[reason] += 1
            continue
        matched.append(np.stack([pair_image(current, previous) for current, previous in zip(images[t], images[t-STEP], strict=True)]))
        common_ticks.append(t)
    frames = np.stack(matched) if matched else np.empty((0, 2, 2, *FRAME), np.uint8)
    require(len(frames) + sum(excluded.values()) == len(enrolled), "Original decision denominator changed")
    return frames, np.asarray(common_ticks, dtype=np.int64), dict(excluded)


def parent_predictions(actor, camera):
    heads = [[], []]
    with torch.inference_mode():
        for batch in torch.from_numpy(camera).split(128):
            output = actor(batch.float() / 255)
            require([x.shape[1] for x in output] == list(EXPECTED_HEADS), "Wrong frozen TH07 policy interface")
            for index, head in enumerate(output[:2]):
                heads[index].append(head.double())
    return [torch.cat(values) for values in heads]


def nll_metrics(actor, pairs, actions):
    if not len(pairs):
        return None
    by_mode = [parent_predictions(actor, pairs[:, j]) for j in range(2)]
    stats = {}
    for head, name in enumerate(("movement", "focus")):
        old, fenced = (values[head] for values in by_mode)
        target = torch.from_numpy(actions[:, head].copy()).long()
        pair = [float(torch.nn.functional.cross_entropy(x, target)) for x in (old, fenced)]
        require(pair[0] > 0 and np.all(np.isfinite(pair)), "Invalid original-label NLL")
        percent = 100 * (pair[0]-pair[1])/pair[0]
        stats[name] = dict(ordinary_nll=pair[0], fenced_nll=pair[1], relative_nll_decrease_percent=percent,
                           argmax_disagreement=float((old.argmax(1) != fenced.argmax(1)).double().mean()))
    return stats


def replay_case(actor, plan, stage, images, reasons, words):
    require(plan["source_id"] == stage.source_id and plan["author"] == stage.author and
            all(1 <= t <= len(stage.replay_words) and word == int(stage.replay_words[t-1]) & MASK
                for t, word in words.items() if t > 0), "Recapture differs from the signed original replay chronology or author")
    frames, ticks, missing = camera_pairs(stage.native_tick, images, reasons, words)
    selected = np.searchsorted(stage.native_tick, ticks)
    require(np.array_equal(stage.native_tick[selected], ticks), "Paired rows do not preserve the original signed decisions")
    result = dict(author=stage.author, source_id=stage.source_id, enrolled=len(stage.native_tick), paired=len(ticks),
                  unknown=len(stage.native_tick)-len(ticks), unknown_reasons=missing,
                  paired_ticks_sha256=digest(ticks.astype("<i8").tobytes()),
                  signed_labels_sha256=digest(stage.actions[selected].astype("<i8").tobytes()),
                  heads=nll_metrics(actor, frames, stage.actions[selected]))
    return result, frames, selected


def prevalence(changed, paired, enrolled):
    require(0 <= changed <= paired <= enrolled and enrolled > 0, "Unaccounted original ordinary deadlines")
    return dict(enrolled=enrolled, paired=paired, unknown=enrolled-paired, changed=changed,
                observed_fraction=changed/paired if paired else None,
                all_deadline_bounds=[changed/enrolled, (changed+enrolled-paired)/enrolled])


def ordinary_case(actor, plan, images, reasons):
    observed = [pair for pair in images.values() if all(frame is not None for frame in pair)]
    changed = sum(not np.array_equal(a, b) for a, b in observed)
    enrolled = len(images)
    report = dict(seed=plan["seed"], gray=prevalence(changed, len(observed), enrolled),
                  unknown_deadlines=dict(Counter(reason for reason in reasons.values() if reason is not None)))
    pairs, ticks, unknown = camera_pairs(sorted(images), images, reasons)
    report.update(paired_contexts=len(ticks), context_unknown_reasons=unknown)
    if len(pairs):
        ordinary, fenced = [parent_predictions(actor, pairs[:, j]) for j in range(2)]
        for j, key in enumerate(("movement", "focus")):
            differ = int((ordinary[j].argmax(1) != fenced[j].argmax(1)).sum())
            report[key] = prevalence(differ, len(pairs), enrolled)
    return report


def ordinary_native_receipt(actor, study, registration_sha256, result_sha256):
    from scripts.score_th07_ordinary_shadow import published_comparison, records, clock_table

    protocol = study / "protocol.json"
    result_path = study / "original-shadow-result.json"
    require(sha(protocol) == registration_sha256 and sha(result_path) == result_sha256,
            "Frozen native ordinary observation or independent report changed")
    plan, observed = load(protocol), load(result_path)
    lane, = plan["lanes"]
    require(plan["role"] == lane["role"] == "train" and plan["checkpoint"] == lane["sha256"] == PARENT and
            plan["type"] == "Original ordinary parent passive camera measurement" and lane["native_rank"] == 1 and
            observed["protocol_sha256"] == registration_sha256 and observed["physical_sources"] == 1 and
            observed["exact_original_controls"] is True, "Ordinary gate requires an independently witnessed original Game Start")
    seed = lane["seed"]
    raw = study / "raw" / f"{seed}-{lane['arm']}"
    source, disposition = load(raw / "source-transfer.json"), load(raw / "disposition.json")
    require(source["protocol_sha256"] == registration_sha256 and
            all(sha(raw / name) == value for name, value in source["member_sha256"].items()) and
            all(disposition[key] == value for key, value in lane.items()), "Ordinary native evidence or roster identity changed")
    shadow = raw / "presentation-shadow"
    manifest = shadow / "shadow-source-hashes.json"
    require(sha(manifest) == observed["shadow_manifest_sha256"] and
            all(sha(shadow / name) == value for name, value in load(manifest).items()), "Ordinary display or publication evidence changed")
    deadlines_path = shadow / "ordinary-action-deadlines.json"
    require(sha(deadlines_path) == observed["original_send_clock_sha256"] == disposition["shadow_deadlines_sha256"],
            "Ordinary action deadline receipt changed")
    deadlines = load(deadlines_path)
    scheduled = plan["paired_shadow"]
    enrolled = list(range(scheduled["first_tick"], scheduled["last_tick"] + 1, STEP))
    require(scheduled["target_ordinal"] == "native_tick-130" and scheduled["arm_tick"] == deadlines["origin_tick"] and
            [r["native_tick"] for r in observed["decisions"]] == enrolled and
            len(enrolled) == observed["registered_windows"], "Registered original display window changed")
    commands = {r["native_tick"]: r for r in deadlines["commands"]}
    controls = {int(r["seq"]): r for r in records(raw / "controls.csv")}
    native = clock_table(records(raw / "native-input.csv"))
    images, reasons = {}, {}
    with np.load(raw / "policy-trace.npz", allow_pickle=False) as trace:
        ticks, gray = trace["native_tick"], trace["frames"]
        for claim in observed["decisions"]:
            t = claim["native_tick"]
            old, fixed = None, None
            if t in commands and t in native:
                command = commands[t]
                i = command["packet_seq"]
                require(0 <= i < len(ticks) and ticks[i] == t and int(controls[i]["tick"]) == t and
                        int(controls[i]["requested"]) == command["requested_mask"] and native[t][0] == command["current_word"],
                        "Ordinary original decision or native control no longer aligns")
                old = gray[i]
                require(old.shape == FRAME and old.dtype == np.uint8 and digest(old) == command["old_gray_sha256"],
                        "Ordinary captured frame changed")
                found = published_comparison(shadow, t, command, old.tobytes(), native)
                require(found == claim, "Ordinary published slot does not reproduce the signed decision")
                if found["paired"]:
                    frame = (shadow / f"slot-{found['target_ordinal']:03d}.bin").read_bytes()
                    fixed = np.frombuffer(frame[META.size:META.size+GRAY], np.uint8).reshape(FRAME)
            require(claim["paired"] == (fixed is not None), "Unknown original observation cannot enter the paired denominator")
            images[t] = (old, fixed)
            reasons[t] = claim.get("reason")
    info = ordinary_case(actor, {"seed": seed}, images, reasons)
    require(info["gray"]["paired"] == observed["compared_windows"] and
            info["gray"]["changed"] == observed["different_gray_windows"] and
            info["gray"]["all_deadline_bounds"] == observed["disagreement_bounds_over_registered"],
            "Original paired byte disagreement or bounds changed")
    info.update(protocol_sha256=registration_sha256, native_score_sha256=result_sha256,
                native_training_rows=0)
    return info


def write_report(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


def evaluate(manifest, expected, parent, output, *, focus_folds=False):
    require(sha(manifest) == expected and sha(parent) == PARENT, "Signed cohort or frozen parent changed")
    roster = load(manifest)
    require(roster["schema"] == SCHEMA and roster["role"] == "train" and roster["parent_sha256"] == PARENT and
            roster["game_sha256"] == GAME, "Frozen TH07 camera comparison required")
    base = manifest.parent
    cases = {(r["bank_sha256"], r["source_id"]): r for r in roster["replay_cases"]}
    require(len(cases) == len(roster["replay_cases"]) == 8, "The camera cohort must preserve eight registered TRAIN authors")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    actor = torch.jit.load(str(parent), map_location="cpu").eval()
    authors, matched_groups = [], [[], []]
    for bank in roster["banks"]:
        study, source = base / bank["study"], base / bank["source"]
        index = read_json(study / "index.json", bank["index_sha256"])
        original_protocol = read_json(study / "protocol.json", index["protocol_sha256"])
        replay_hashes = {row["id"]: row["original_sha256"] for row in original_protocol["roles"] if row["role"] == "train"}
        for stage in training_stages(study, source, bank["index_sha256"], stage_number=1, optimizer_cap=False):
            case = cases.pop((bank["index_sha256"], stage.source_id))
            plan, images, reasons, words = open_capture(case, base, REPLAY)
            require(plan["bank_sha256"] == bank["index_sha256"] and plan["original_replay_sha256"] == replay_hashes[stage.source_id],
                    "Paired source recapture is not the registered original replay")
            row, pairs, selected = replay_case(actor, plan, stage, images, reasons, words)
            if focus_folds and len(pairs):
                from scripts.fit_th07_focus_only import EARLY_END, collect_stage
                ticks = stage.native_tick[selected]
                if np.any(ticks < EARLY_END) and np.any(ticks >= EARLY_END):
                    for i, groups in enumerate(matched_groups):
                        groups.append(collect_stage(actor, stage.author, pairs[:, i], stage.actions[selected], ticks))
            authors.append(row)
    require(not cases and len(authors) == 8 and len({r["author"].casefold() for r in authors}) == 8,
            "Unexpected author role, replay substitution or duplicated TRAIN original")
    lives = []
    for row in roster.get("ordinary_cases", []):
        if "native_result_sha256" in row:
            lives.append(ordinary_native_receipt(actor, base / row["directory"], row["registration_sha256"], row["native_result_sha256"]))
        else:
            plan, images, reasons, _ = open_capture(row, base, ORDINARY)
            lives.append(ordinary_case(actor, plan, images, reasons))
    require(len(lives) == len({r["seed"] for r in lives}), "Duplicated physical ordinary credit")
    live = prevalence(*[sum(r["gray"][k] for r in lives) for k in ("changed", "paired", "enrolled")]) if lives else None
    scored = [row for row in authors if row["heads"] is not None]
    macro = {}
    for head in ("movement", "focus"):
        if scored:
            values = {key: float(np.mean([r["heads"][head][key] for r in scored])) for key in ("ordinary_nll", "fenced_nll", "argmax_disagreement")}
            values["relative_nll_decrease_percent"] = 100 * (values["ordinary_nll"]-values["fenced_nll"])/values["ordinary_nll"]
            macro[head] = values
    wins = sum(row["heads"]["movement"]["relative_nll_decrease_percent"] >= 2 for row in scored)
    live_observed = live["observed_fraction"] if live else None
    replay_gate = wins >= 6
    ordinary_gate = live_observed is not None and live_observed >= .10
    result = dict(schema=SCHEMA, manifest_sha256=expected, parent_sha256=PARENT, role="train", capture_scope=REPLAY,
                  authors=authors, macro=macro, evaluable_authors=len(scored), movement_improvement_at_least_two_percent_authors=wins,
                  replay_enrolled_decisions=sum(row["enrolled"] for row in authors), replay_paired_decisions=sum(row["paired"] for row in authors),
                  replay_diagnostic_gate=replay_gate, ordinary_cases=lives, ordinary_gray=live,
                  replay_gate_status="pass" if replay_gate else "insufficient_pairs" if len(scored) < 6 else "below_threshold",
                  ordinary_disagreement_gate=ordinary_gate,
                  ordinary_gate_status="unmeasured" if live_observed is None else "pass" if ordinary_gate else "below_threshold",
                  ordinary_lower_bound_at_least_ten_percent=bool(live and live["all_deadline_bounds"][0] >= .10))
    if focus_folds:
        from scripts.fit_th07_focus_only import evaluate as evaluate_focus
        fitted = dict(complete_author_groups=len(matched_groups[0]), fit_performed=False)
        if len(matched_groups[0]) == 8:
            for name, groups in zip(("ordinary", "fenced"), matched_groups, strict=True):
                folds, scores, controls = evaluate_focus(groups)
                fitted[name] = dict(folds=folds, macro=scores, wins_over_controls=controls)
            fitted["fit_performed"] = True
        result["same_mode_leave_one_train_author_out"] = fitted
    write_report(output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("authors", "ordinary_cases", "same_mode_leave_one_train_author_out")}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path, nargs="?")
    cli.add_argument("--manifest-sha256")
    cli.add_argument("--ordinary-study", type=Path)
    cli.add_argument("--registration-sha256")
    cli.add_argument("--native-result-sha256")
    cli.add_argument("--parent", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--focus-folds", action="store_true")
    args = cli.parse_args()
    if args.ordinary_study:
        require(args.manifest is None and args.registration_sha256 and args.native_result_sha256 and not args.focus_folds and
                sha(args.parent) == PARENT, "Native-only scoring needs the exact registration, report and parent without a TRAIN cohort")
        torch.set_num_threads(2)
        actor = torch.jit.load(str(args.parent), map_location="cpu").eval()
        ordinary = ordinary_native_receipt(actor, args.ordinary_study, args.registration_sha256, args.native_result_sha256)
        observed = ordinary["gray"]["observed_fraction"]
        ordinary.update(ordinary_disagreement_gate=observed is not None and observed >= .10,
                        paired_replay_training_rows=0)
        write_report(args.output, ordinary)
        print(json.dumps(ordinary, indent=2))
    else:
        require(args.manifest is not None and args.manifest_sha256, "A frozen TRAIN pairing manifest and expected SHA256 are required")
        evaluate(args.manifest, args.manifest_sha256, args.parent, args.output, focus_folds=args.focus_folds)
