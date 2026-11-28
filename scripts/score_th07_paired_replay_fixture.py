"""Score a separately registered original human-replay engineering capture."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import torch

from scripts.score_th07_paired_camera import (
    GRAY, MASK, camera_pairs, digest, load, nll_metrics, prevalence, slot_camera, write_report,
)
from scripts.th07_retail_bank import read_json, training_stages
from scripts.th07_retail_fragment_intake import FRAME, GAME, PARENT, require, sha


BANK = "3178f7e13d71e636d01a9a3352bbf50a04bbb39d92231826977a16cc3fd754c3"
RAW = "raw/replay/"


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return [{name: int(value) for name, value in row.items()} for row in csv.DictReader(stream)]


def score(args):
    study, parent = args.study, args.parent
    raw = study / "capture/raw/replay"
    registration, result_path = study / "registration.json", study / "independent.json"
    archive = study / args.archive_name
    require(sha(parent) == PARENT and sha(registration) == args.registration_sha256 and sha(result_path) == args.result_sha256 and
            sha(archive) == args.archive_sha256, "Frozen engineering replay context changed")
    plan, report = load(registration), load(result_path)
    require(plan["role"] == report["role"] == "engineering" and plan["source_role"] == report["source_role"] == "train" and
            plan["executable_sha256"] == GAME and plan["stage"] == 1 and plan["difficulty"] == "Normal" and plan["shot"] == "Reimu A",
            "Engineering replay must remain outside author-gate evidence")
    index = read_json(args.bank_study / "index.json", args.bank_index_sha256)
    frozen = read_json(args.bank_study / "protocol.json", index["protocol_sha256"])
    identity, = [r for r in frozen["roles"] if r["id"] == plan["source_id"]]
    require(identity["role"] == "train" and identity["author"] == plan["author"] == report["author"] and
            identity["original_sha256"] == plan["replay_sha256"] == report["source_sha256"], "Engineering replay uses a different historical source")
    registered = range(plan["first"], plan["last"] + 1, plan["tick_spacing"])
    require(plan["proposed_ordinal"] == "tick-130" and len(registered) == report["expected"] and
            [r["tick"] for r in report["rows"]] == list(registered), "Engineering decision ordinal or schedule changed")
    member_paths = {"registration.json": registration}
    member_paths.update({RAW + name: raw / name for name in ("legacy.csv", "legacy-gray.bin", "native-ticks.csv", "drawable-binding.csv")})
    for row in report["rows"]:
        if row["available"]:
            prefix = f"slot-{row['ordinal']:03d}"
            member_paths.update({RAW + prefix + ext: raw / (prefix + ext) for ext in (".bin", ".published")})
    with tarfile.open(archive, "r:gz") as source:
        for name, path in member_paths.items():
            with source.extractfile(name) as member:
                require(hashlib.file_digest(member, "sha256").hexdigest() == sha(path), f"Original replay archive member changed: {name}")

    stage = next(s for s in training_stages(args.bank_study, args.bank_source, args.bank_index_sha256, stage_number=1, optimizer_cap=False)
                 if s.source_id == plan["source_id"])
    native = {row["tick"]: row for row in table(raw / "native-ticks.csv")}
    words = {}
    for t, row in native.items():
        require(row["stage"] == 1 and row["flags"] == 12 and row["cursor"] == row["base"] + 44 + 4*t and 2 <= t <= len(stage.replay_words) and
                row["word"] == stage.replay_words[t-1] and row["previous"] == stage.replay_words[t-2],
                "Playback readback differs from the frozen original role or next-input labels")
        words[t] = row["word"] & MASK
    legacy = table(raw / "legacy.csv")
    frames = np.fromfile(raw / "legacy-gray.bin", np.uint8).reshape(-1, *FRAME)
    require(len(legacy) == len(frames) and len({r["tick"] for r in legacy}) == len(legacy), "Missing or duplicate original gray")
    ordinary = {row["tick"]: (row, frame) for row, frame in zip(legacy, frames, strict=True)}
    images, reasons, signed_absent, ages = {}, {}, [], Counter()
    for claim in report["rows"]:
        t, ordinal = claim["tick"], claim["ordinal"]
        if t not in ordinary or t not in native:
            require(claim["available"] is False, "Reported pair lacks actual original legacy camera or clock")
            images[t], reasons[t] = (None, None), "missing_same_tick_ordinary_camera" if t not in ordinary else "missing_native_deadline"
            continue
        row, gray = ordinary[t]
        deadline = native[t]["last_sample_begin_ns"]
        require(row["stage"] == 1 and row["flags"] == 12 and row["cursor"] == row["base"]+44+4*t and
                row["now"] == native[t]["word"] and row["previous"] == native[t]["previous"] and
                row["begin_ns"] <= row["end_ns"] <= row["after_ns"] < native[t+1]["first_sample_begin_ns"] and
                deadline < native[t+1]["first_sample_begin_ns"] and
                deadline == claim["before_next_input_deadline_ns"] and digest(gray) == claim["ordinary_camera_sha256"],
                "Replay camera did not preserve the actual conservative deadline")
        require([native[k]["word"] for k in range(t+1, t+5)] == claim["future_consumed_words"], "Engineering target words changed")
        index = np.searchsorted(stage.native_tick, t)
        if index < len(stage.native_tick) and stage.native_tick[index] == t:
            require(stage.actions[index].tolist() == claim["action"], "Original engineering target changed")
        else:
            signed_absent.append(t)
        fenced, reason = None, "not_committed_when_polled"
        if claim["available"]:
            stem = raw / f"slot-{ordinal:03d}"
            receipt = claim["shadow"]
            require(ordinal == t-130 and receipt["target_ordinal"] == ordinal and receipt["native_tick"] == t and
                    receipt["action_deadline_guest_monotonic_ns"] == deadline and
                    receipt["slot_published_ns"] == int(stem.with_suffix(".published").read_text()), "Replay slot was not published by its conservative deadline")
            fenced, reason = slot_camera(stem.with_suffix(".bin").read_bytes(), receipt, words)
            require(fenced is not None and digest(fenced) == claim["committed_fenced_gray_sha256"], "Replay fenced gray proof changed")
            ages[str(receipt["source_age_ticks"])] += 1
        images[t], reasons[t] = (gray, fenced), reason
    pairs, ticks, excluded = camera_pairs(registered, images, reasons, words)
    require(ticks.tolist() == report["accepted_adjacent_history_targets"], "Exact engineering contexts changed")
    original_targets = ticks.tolist()
    excluded_labels = np.isin(ticks, signed_absent)
    missing_labels = ticks[excluded_labels].tolist()
    if excluded_labels.any():
        excluded["missing_frozen_label"] = int(excluded_labels.sum())
        pairs, ticks = pairs[~excluded_labels], ticks[~excluded_labels]
    torch.set_num_threads(2)
    actor = torch.jit.load(str(parent), map_location="cpu").eval()
    score = nll_metrics(actor, pairs, stage.actions[np.searchsorted(stage.native_tick, ticks)])
    compared = [(a, b) for a, b in images.values() if a is not None and b is not None]
    changed = sum(not np.array_equal(a, b) for a, b in compared)
    require(len(compared) == report["available_before_next_input"] and len(compared)-changed == report["exactly_identical_gray"],
            "Engineering replay disagreement changed")
    metrics = dict(role="engineering", source_role="train", author=stage.author, source_id=stage.source_id,
                   registration_sha256=args.registration_sha256, result_sha256=args.result_sha256, archive_sha256=args.archive_sha256,
                   parent_sha256=PARENT, signed_original_bank_sha256=args.bank_index_sha256, paired_contexts=len(ticks), unknown_contexts=excluded,
                   physical_context_target_ticks=original_targets, matched_original_label_ticks=ticks.tolist(),
                   missing_frozen_label_target_ticks=missing_labels, fenced_age_ticks=dict(ages),
                   unavailable_original_observation_ticks={str(t): reason for t, reason in reasons.items() if reason is not None},
                   early_replay_gray=prevalence(changed,len(compared),len(registered)), heads=score,
                   author_gate_rows=0, ordinary_gate_rows=0, training_updates=0)
    return metrics


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "bank_study", "bank_source", "parent", "output"):
        cli.add_argument(name, type=Path)
    for name in ("registration", "result", "archive"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--bank-index-sha256", default=BANK)
    cli.add_argument("--archive-name", default="original-th07-greeny-replay-paired-camera.tar.gz")
    args = cli.parse_args()
    metrics = score(args)
    write_report(args.output, metrics)
    print(json.dumps(metrics, indent=2))
