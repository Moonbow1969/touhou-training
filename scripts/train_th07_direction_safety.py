"""Fit and score TH07 direction safety with leave-one-original-source-out validation.

The cohort JSON has schema, role, parent_sha256, horizon_native_ticks and rows.
Each row supplies study (relative to the manifest), source_group (original credit
seed unless the original protocol names a common group), protocol_sha256,
result_sha256, prior_gray_sha256, and prefix_sha256 (the prefix decision ledger).
Retrospective rows also bind reference_sha256 (the native source archive).
Prospective rows bind prefix_camera_sha256 (the full prior original camera tape).
Shared-seek rows bind derived_registration_sha256 and shared_prefix_sha256 in
addition to the retrospective fields. Their roster credit remains one group.

Each label describes one direction applied for eight verified native ticks,
followed by the frozen parent. Risk covers 64 original ticks from intervention.
Later observed misses are reported separately from the model's 64-tick target.
The optional minimum_mixed_source_groups and compare_direction_prior fields
freeze the development intake and the same-fold nonvisual comparison.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import tarfile
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fit_th07_stage1_movement_head import encode
from scripts.score_th07_direction_snapshot import ARMS, ORIGINAL_CAMERA_BYTES, decisions, inspect
from scripts.score_th07_held_practice import save
from scripts.th07_retail_fragment_intake import FRAME, HUD_RGB, PARENT, require, sha


SCHEMA = "th07-native-direction-safety-v1"
HORIZON = 64
BIN = 8
GRAY_BYTES = math.prod(FRAME)
HEADER = struct.Struct("<6IQ")
HEADER_KEYS = ("kind", "index", "tick", "word", "spares", "bombs", "camera_ns")
SEED = 21769530
STEPS = 300
H160 = 160
MAX_KL_NATS = 0.02


def load(path):
    return json.loads(path.read_bytes())


def verify_archive_members(archive, folder, names):
    with tarfile.open(archive, "r:gz") as tar:
        for name in names:
            path = f"{folder.name}/{name}"
            member = tar.getmember(path)
            require(member.isfile(), f"Not an archived original file: {path}")
            with tar.extractfile(member) as source:
                require(hashlib.file_digest(source, "sha256").hexdigest() == sha(folder / name),
                        f"Extracted original file differs from its archive: {path}")


def camera_pair(study, prefix, pivot=None):
    selected = prefix[-1]
    primary = study / "d4/native/selected-camera.bin"
    packet = primary.read_bytes()
    require(len(packet) == HEADER.size + ORIGINAL_CAMERA_BYTES and
            HEADER.unpack_from(packet) == tuple(selected[k] for k in HEADER_KEYS),
            "Frozen original camera packet clock or shape differs from the selected state")
    require(all((study / arm / "native/selected-camera.bin").read_bytes() == packet for arm in ARMS),
            "Frozen original state camera packet differs across direction arms")
    anchor_pixels = packet[HEADER.size:]
    frozen_prior = (study / "prior-gray.bin").read_bytes()
    require(len(frozen_prior) == GRAY_BYTES and hashlib.sha256(anchor_pixels).hexdigest() == selected["camera_sha256"],
            "Frozen visual input differs from the original camera ledger")
    if pivot is None:
        require(len(prefix) >= 2 and prefix[-2]["index"] + 1 == selected["index"],
                "No adjacent pre-anchor original observation")
        with (study / "prefix/original-gray-hud.bin").open("rb") as tape:
            require(tape.seek(0, 2) == len(prefix) * ORIGINAL_CAMERA_BYTES,
                    "Original prefix camera count differs from ledger")
            tape.seek(-2 * ORIGINAL_CAMERA_BYTES, 2)
            previous_packet = tape.read(ORIGINAL_CAMERA_BYTES)
            require(tape.read() == anchor_pixels and previous_packet[:GRAY_BYTES] == frozen_prior and
                    hashlib.sha256(previous_packet).hexdigest() == prefix[-2]["camera_sha256"],
                    "Frozen pixels did not match their adjacent original cameras")
        payload, prior = anchor_pixels, frozen_prior
    else:
        rows = decisions(study / "source/decisions.ndjson")
        offset = pivot["index"] - selected["index"]
        keys = ("index", "tick", "camera_sha256")
        zero_difference = selected["index"] == 0 and frozen_prior == anchor_pixels[:GRAY_BYTES]
        require(0 <= offset < len(rows) and (offset > 0 or zero_difference) and
                all(rows[0][k] == selected[k] for k in keys) and
                all(rows[offset][k] == pivot[k] for k in keys), "Reference pivot differs from its original camera ledger")
        with (study / "source/original-gray-hud.bin").open("rb") as tape:
            require(tape.read(ORIGINAL_CAMERA_BYTES) == anchor_pixels,
                    "The original reference disagrees with the first snapshot camera")
            prior = frozen_prior
            if offset:
                tape.seek((offset - 1) * ORIGINAL_CAMERA_BYTES)
                before = tape.read(ORIGINAL_CAMERA_BYTES)
                require(rows[offset - 1]["index"] + 1 == pivot["index"] and
                        hashlib.sha256(before).hexdigest() == rows[offset - 1]["camera_sha256"],
                        "The real pivot predecessor does not match the original reference camera")
                prior = before[:GRAY_BYTES]
            tape.seek(offset * ORIGINAL_CAMERA_BYTES)
            payload = tape.read(ORIGINAL_CAMERA_BYTES)
        require(len(payload) == ORIGINAL_CAMERA_BYTES and hashlib.sha256(payload).hexdigest() == pivot["camera_sha256"],
                "The chosen intervention camera does not match the reference source")
    return visual_pair(payload, prior)


def visual_pair(payload, prior):
    require(len(payload) == ORIGINAL_CAMERA_BYTES and len(prior) == GRAY_BYTES, "Malformed original visual input")
    current = np.frombuffer(payload[:GRAY_BYTES], dtype=np.uint8).reshape(FRAME)
    delta = np.abs(current.astype(np.int16) - np.frombuffer(prior, dtype=np.uint8).reshape(FRAME)).astype(np.uint8)
    hud = np.frombuffer(payload[GRAY_BYTES:], dtype=np.uint8).reshape(HUD_RGB)
    return np.stack((current, delta)), hud


def label(arm, i):
    miss = arm["native_miss_within_horizon"]
    tick = arm["alive_until_tick"]
    require(arm["direction"] == i and arm["qualified"] and type(miss) is bool and
            type(tick) is int and 0 < tick <= arm["observed_native_ticks"] and
            miss == (arm["actual_misses"] > 0) == (tick <= HORIZON and bool(arm["all_branches_native_miss_events"])) and
            (miss or tick >= HORIZON), "Inconsistent original miss/censor label")
    return miss, min(tick, HORIZON)


def assert_claims(signed, recomputed):
    """Check every published claim while allowing newer verifier diagnostics."""
    if isinstance(signed, dict):
        return isinstance(recomputed, dict) and all(k in recomputed and assert_claims(v, recomputed[k])
                                                   for k, v in signed.items())
    return signed == recomputed


def verify_native_archive(archive, folder):
    native = folder / "native"
    members = ["decisions.ndjson", "original-gray-hud.bin", "native/archive.sealed", "native/events.bin",
               "native/applied.csv", "native/native-input.csv", "native/selected-camera.bin"]
    recording = [name for name in ("practice-record-prefix.bin", "record-stage1.bin") if (native / name).is_file()]
    require(recording, "Branch did not retain its original recording slots")
    verify_archive_members(archive, folder, members + [f"native/{name}" for name in recording])


def derived_visual_pair(study, row, plan, result):
    from scripts.score_th07_derived_direction_snapshot import inspect as inspect_derived

    require(plan["source_limit"] == 1 and row["source_group"] == plan["seed"] and result["unique_states"] == 1 and
            row["shared_prefix_sha256"] == result["shared_prefix_proof_sha256"] == sha(study / "shared-prefix-proof.json") and
            row["derived_registration_sha256"] == sha(study / "derived-registration.json"),
            "Shared-prefix source is outside its single original credit or preregistered physical seek")
    require(assert_claims(result, inspect_derived(study, row["derived_registration_sha256"])),
            "Original shared prefix and independent suffix controls do not reproduce the signed result")
    sampler = torch.Generator(device="cpu")
    for name in ("presample-rng.bin", "pivot-presample-rng.bin"):
        sampler.set_state(torch.from_numpy(np.fromfile(study / name, dtype=np.uint8)))
        require(sampler.initial_seed() == plan["seed"], "Stored sampler state does not belong to the registered original")
    packet = (study / "seek/pivot-pending-camera.bin").read_bytes()
    return visual_pair(packet[HEADER.size:], (study / "pivot-prior-gray.bin").read_bytes())


def contact_binding(study, row, plan, result):
    proof_path, registration_path = study / "contact-pivot-proof.json", study / "registration.json"
    release = study / f"th07-original-direction-train-{plan['seed']}.zip"
    require(sha(proof_path) == row["contact_proof_sha256"] and sha(registration_path) == row["contact_registration_sha256"] and
            sha(release) == row["contact_release_sha256"], "Contact original proof, enrollment or evidence archive changed")
    phase, original = load(proof_path), load(registration_path)
    require(original["role"] == plan["role"] == "train" and original["seed"] == plan["seed"] and
            original["parent_sha256"] == PARENT and original["reference_contact_lookback"] == plan["reference_contact_lookback"] and
            original["followup_ticks"] == plan["followup_ticks"] == 160, "Contact original differs from its frozen registration")
    with ZipFile(release) as archive:
        files = ("registration.json", "protocol.json", "contact-pivot-proof.json", "independent-result.json", "reference-pivot.json",
                 "prefix/decisions.ndjson", "prior-gray.bin", *(f"{arm}-evidence.tar.gz" for arm in (*ARMS, "natural", "source")))
        for name in files:
            with archive.open(name) as evidence:
                require(hashlib.file_digest(evidence, "sha256").hexdigest() == sha(study / name), f"Contact source archive member changed: {name}")
    pivot = result["lookback_intervention"]
    lead = plan["reference_contact_lookback"]
    require(phase["eligible"] is True and phase["fit_or_held_rows"] == 0 and
            phase["source_protocol_sha256"] == sha(study / "protocol.json") and phase["requested_lookback"] == lead and
            24 <= lead <= phase["contact_minus_pivot"] <= min(48, lead + 3) and phase["miss_minus_contact"] == 15 and
            phase["tick"] == pivot["tick"] and phase["camera_sha256"] == pivot["camera_sha256"] and
            phase["first_contact"] == pivot["reference_contact_tick"] == pivot["tick"] + phase["contact_minus_pivot"] and
            phase["first_committed_miss"] == pivot["reference_native_miss_counter_tick"] == phase["first_contact"] + 15 and
            pivot["contact_proof_sha256"] == row["contact_proof_sha256"], "Contact selection does not match the observed original clocks")
    source = study / "source"
    native = source / "native"
    record, = [native / name for name in ("record-stage1.bin", "practice-record-prefix.bin") if (native / name).is_file()]
    require(sha(record) == phase["stage_sha256"] and sha(source / "decisions.ndjson") == phase["decisions_sha256"] and
            sha(source / "original-gray-hud.bin") == phase["camera_tape_sha256"] and sha(native / "native-input.csv") == phase["native_log_sha256"],
            "Native contact evidence no longer matches the immutable source")
    stage = record.read_bytes()
    auxiliary = np.frombuffer(stage[44:], dtype="<u2").reshape(-1, 2)[:, 1]
    contact, miss = int(np.flatnonzero(auxiliary & 2)[0]), int(np.flatnonzero(auxiliary & 4)[0])
    require((contact, miss) == (phase["first_contact"], phase["first_committed_miss"]) and
            digest_contact_slot(stage, contact) == phase["contact_slot_sha256"] and
            digest_contact_slot(stage, miss) == phase["miss_slot_sha256"], "Original first contact or commit slots did not reproduce")
    return dict(timing_regime="verified_first_contact_lookback", first_contact_tick=contact, first_committed_miss_tick=miss,
                actual_contact_lead_native_ticks=phase["contact_minus_pivot"], contact_proof_sha256=row["contact_proof_sha256"],
                direct_player_state_witness=False)


def digest_contact_slot(stage, tick):
    return hashlib.sha256(stage[44+4*tick:48+4*tick]).hexdigest()


def verify_binding(row, base):
    study = (base / row["study"]).resolve(strict=True)
    files = {"protocol_sha256": "protocol.json", "result_sha256": "independent-result.json",
             "prior_gray_sha256": "prior-gray.bin", "prefix_sha256": "prefix/decisions.ndjson"}
    require(all(sha(study / path) == row[key] for key, path in files.items()),
            f"TRAIN source digests disagree with the frozen cohort: {study.name}")
    protocol = load(study / "protocol.json")
    result = load(study / "independent-result.json")
    require(protocol["role"] == result["role"] == "train" and
            protocol["parent_sha256"] == PARENT and protocol["seed"] == result["seed"] and
            protocol["horizon_native_ticks"] == result["horizon_native_ticks"] == HORIZON and
            row["source_group"] == protocol.get("original_source_group", protocol["seed"]) and
            type(row["source_group"]) is int and row["source_group"] > 0,
            "Only frozen original TRAIN sources grouped by original credit may enter the cohort")
    require(result["direction_qualified"] == 9 and result["same_neutral_repetition"],
            "The nine original directions or duplicate neutral witness failed qualification")
    pivot = result.get("lookback_intervention")
    require((pivot is not None) == ("reference_miss_lookback" in protocol), "Signed intervention selection is incomplete")
    derived = row.get("derived_registration_sha256") is not None
    require(derived == ("shared_prefix_proof_sha256" in result), "Shared physical-seek provenance is underspecified")
    if pivot is not None:
        reference = study / "source-evidence.tar.gz"
        require(sha(reference) == row["reference_sha256"], "Reference archive changed")
        if not derived:
            verify_native_archive(reference, study / "source")
    else:
        require(sha(study / "prefix/original-gray-hud.bin") == row["prefix_camera_sha256"],
                "Prospective original prefix camera tape changed")
    prefix = decisions(study / "prefix/decisions.ndjson")
    require(prefix[-1]["index"] == len(prefix) - 1, "Original branch prefix indexes are inconsistent")
    if derived:
        require(pivot is not None, "Shared physical seek needs a verified reference intervention")
        x, hud = derived_visual_pair(study, row, protocol, result)
    else:
        for arm in (*ARMS, "natural") if pivot is not None else ARMS:
            verify_native_archive(study / f"{arm}-evidence.tar.gz", study / arm)
        require(assert_claims(result, inspect(study)), "Original controls and labels no longer reproduce the signed independent result")
        x, hud = camera_pair(study, prefix, pivot=pivot)
    contact = contact_binding(study, row, protocol, result) if "reference_contact_lookback" in protocol else None
    labels = [label(result["arms"][f"d{i}"], i) for i in range(9)]
    miss, tick = map(np.asarray, zip(*labels, strict=True))
    state = pivot or prefix[-1]
    followup = []
    for i in range(9):
        branch = result["arms"][f"d{i}"]
        first_miss = branch["alive_until_tick"] if branch["all_branches_native_miss_events"] else None
        followup.append(dict(direction=i, first_native_miss_relative_tick=first_miss,
                             observed_native_ticks=branch["observed_native_ticks"]))
    return dict(seed=result["seed"], group=row["source_group"], tick=state["tick"],
                camera=state["camera_sha256"], prefix_sha256=row["prefix_sha256"],
                x=x, hud=hud, miss=miss, duration=tick, followup=followup,
                reference_sha256=row.get("reference_sha256"), shared_physical_seek=derived, contact=contact,
                reference_miss_lookback=protocol.get("reference_miss_lookback"),
                actual_reference_first_miss=result["natural"]["alive_until_tick"] if pivot is not None else None)


class DirectionHazard(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.movement = nn.Linear(n_features, 9)
        self.time = nn.Parameter(torch.full((HORIZON // BIN,), -3.0))
        nn.init.zeros_(self.movement.weight)
        nn.init.zeros_(self.movement.bias)

    def forward(self, features):
        return self.movement(features).unsqueeze(-1) + self.time


def fold_fit(features, miss, ticks, groups, train, evaluate):
    # Standardization and optimizer weights are computed exclusively from this fold's training credits.
    x = features[train]
    mean = x.mean(0)
    spread = x.std(0, unbiased=False)
    std = spread.clamp_min(0.03)
    x = (x - mean) / std
    group_sizes = Counter(groups[train].tolist())
    weights = torch.tensor([1 / group_sizes[g] for g in groups[train].tolist()], dtype=torch.float32)
    weights /= weights.sum()
    last_bin = (ticks[train] - 1) // BIN
    bins = torch.arange(HORIZON // BIN)
    observed = bins <= last_bin.unsqueeze(-1)
    event = (bins == last_bin.unsqueeze(-1)) & miss[train].unsqueeze(-1)
    model = DirectionHazard(x.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.03)
    for _ in range(STEPS):
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, event.float(), reduction="none")
        objective = ((loss * observed).sum(dim=-1).mean(dim=-1) * weights).sum()
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
    with torch.inference_mode():
        survival = F.logsigmoid(-model((features[evaluate] - mean) / std)).cumsum(-1).exp()
        risk = (1 - survival[..., -1]).numpy()
        restricted_time = (BIN * (1 + survival[..., :-1].sum(-1))).numpy()
    fit_record = dict(training_snapshot_count=len(train), training_varying_features=int((spread > 1e-7).sum()),
                      learned_visual_weight_l2=float(model.movement.weight.detach().norm()))
    return risk, restricted_time, fit_record


def pair_rank(preference, miss):
    differences = preference[~miss, None] - preference[miss]
    return float(((differences > 0) + 0.5 * (differences == 0)).mean()) if differences.size else None


def calibration(risk, miss):
    scores, observed = risk.flatten(), miss.flatten()
    clipped = scores.clip(1e-7, 1 - 1e-7)
    bins = []
    for lower, upper in zip((0, .25, .5, .75), (.25, .5, .75, 1.01), strict=True):
        held = (lower <= scores) & (scores < upper)
        if np.any(held):
            bins.append(dict(bounds=[lower, min(upper, 1.0)], count=int(held.sum()),
                             mean_risk=float(scores[held].mean()), realized_rate=float(observed[held].mean())))
    return dict(directions=len(scores), mean_risk=float(scores.mean()), realized_rate=float(observed.mean()),
                brier=float(np.square(scores - observed).mean()),
                negative_log_likelihood=float(-np.where(observed, np.log(clipped), np.log1p(-clipped)).mean()),
                reliability_bins=bins)


def paired_source_interval(values):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    draws = values[rng.integers(len(values), size=(20_000, len(values)))].mean(1)
    return dict(source_count=len(values), mean=float(values.mean()),
                descriptive_95_interval=np.quantile(draws, (.025, .975)).tolist(), resamples=20_000)


def constrained_direction_weights(logits, risk):
    def weights(tilt):
        shifted = logits - tilt * risk
        logp = shifted - np.logaddexp.reduce(shifted)
        return np.exp(logp), logp

    parent, base = weights(0)
    lo, hi = 0., 128.
    for _ in range(36):
        mid = (lo + hi) / 2
        candidate, logp = weights(mid)
        if candidate @ (logp - base) <= MAX_KL_NATS:
            lo = mid
        else:
            hi = mid
    candidate, logp = weights(lo)
    return parent, candidate, float(candidate @ (logp - base))


def exact_h160_distribution_diagnostic(data, folds):
    observed = {}
    for row in data:
        timed = row["followup"]
        if all(item["first_native_miss_relative_tick"] is not None or item["observed_native_ticks"] >= H160 for item in timed):
            observed[(row["seed"], row["tick"])] = np.array([min(item["first_native_miss_relative_tick"] or H160, H160)
                                                             for item in timed], dtype=np.float64)
    case_groups = []
    for fold in folds:
        cases = []
        for row in fold["snapshots"]:
            time_to_miss = observed.get((row["seed"], row["native_tick"]))
            if time_to_miss is None:
                continue
            weights, tilted, kl = constrained_direction_weights(np.asarray(row["parent_movement_logits"]),
                                                                 np.asarray(row["predicted_miss_by_64"]))
            cases.append(dict(seed=row["seed"], parent_expected_ticks=float(weights @ time_to_miss),
                              candidate_expected_ticks=float(tilted @ time_to_miss), actual_restricted_ticks=time_to_miss.tolist(),
                              parent_direction_weights=weights.tolist(), kl_tilted_direction_weights=tilted.tolist(), kl_nats=kl))
        if cases:
            gain = float(np.mean([row["candidate_expected_ticks"] - row["parent_expected_ticks"] for row in cases]))
            case_groups.append(dict(source_group=fold["original_source_group"], expected_ticks_gain=gain, cases=cases))
    if len(case_groups) < 20:
        return dict(exact_groups=len(case_groups), required_groups=20)
    return dict(max_kl_nats=MAX_KL_NATS, groups=case_groups,
                forced_eight_tick_intervention=True, learned_tilt_uses_out_of_fold_h64_scores=True,
                cross_source_difference=paired_source_interval([row["expected_ticks_gain"] for row in case_groups]))


def evaluate_cohort(data, parent, compare_direction_prior=False):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    actor = torch.jit.load(str(parent), map_location="cpu").eval()
    frames = np.stack([r["x"] for r in data])
    visual, delta = encode(actor, frames, "cpu")
    with torch.inference_mode():
        hud = F.adaptive_avg_pool2d(torch.from_numpy(np.stack([r["hud"] for r in data])).float() / 255, (4, 8))
        features = torch.cat((visual, hud.flatten(1)), dim=1)
        frozen_preference = actor(torch.from_numpy(frames).float() / 255)[0].numpy()
    miss = np.stack([r["miss"] for r in data])
    ticks = torch.from_numpy(np.stack([r["duration"] for r in data]))
    groups = np.array([r["group"] for r in data])
    folds = []
    for group in sorted(set(groups.tolist())):
        train = np.flatnonzero(groups != group)
        test = np.flatnonzero(groups == group)
        risk, times, fit_record = fold_fit(features, torch.from_numpy(miss), ticks, groups, train, test)
        rows = [dict(seed=data[i]["seed"], native_tick=data[i]["tick"], miss=miss[i].tolist(),
                     observed_time=ticks[i].tolist(), predicted_miss_by_64=risk[j].tolist(),
                     predicted_restricted_ticks=times[j].tolist(), parent_movement_logits=frozen_preference[i].tolist(),
                     model_pair_accuracy=pair_rank(-risk[j], miss[i]), parent_pair_accuracy=pair_rank(frozen_preference[i], miss[i]))
                for j, i in enumerate(test)]
        mixed = [r for r in rows if r["model_pair_accuracy"] is not None]
        summary = {key: float(np.mean([r[key] for r in mixed])) if mixed else None
                   for key in ("model_pair_accuracy", "parent_pair_accuracy")}
        fold = dict(original_source_group=group, training_groups=sorted(set(groups[train].tolist())),
                    chance_pair_accuracy=0.5 if mixed else None, calibration_h64=calibration(risk, miss[test]),
                    mixed_snapshot_count=len(mixed), snapshots=rows, **fit_record, **summary)
        if compare_direction_prior:
            prior_risk, _, _ = fold_fit(torch.zeros_like(features[:, :1]), torch.from_numpy(miss), ticks, groups, train, test)
            for row, j, probabilities in zip(rows, test, prior_risk, strict=True):
                row.update(prior_pair_accuracy=pair_rank(-probabilities, miss[j]), prior_miss_by_64=probabilities.tolist())
            fold["prior_pair_accuracy"] = float(np.mean([r["prior_pair_accuracy"] for r in mixed])) if mixed else None
            fold["prior_calibration_h64"] = calibration(prior_risk, miss[test])
        folds.append(fold)
    scored = [r for r in folds if r["mixed_snapshot_count"]]
    keys = ("model_pair_accuracy", "parent_pair_accuracy", "prior_pair_accuracy") if compare_direction_prior else (
        "model_pair_accuracy", "parent_pair_accuracy")
    means = {key: float(np.mean([r[key] for r in scored])) for key in keys}
    report = dict(max_frozen_representation_error=delta, folds=folds, mixed_source_macro=means)
    if compare_direction_prior and len(scored) >= 8:
        report["paired_source_visual_minus_prior"] = paired_source_interval(
            [row["model_pair_accuracy"] - row["prior_pair_accuracy"] for row in scored])
    if compare_direction_prior and len(folds) >= 20:
        report["offline_exact_h160_direction_distribution"] = exact_h160_distribution_diagnostic(data, folds)
    return report


def run(manifest, expected_sha, parent, output):
    require(sha(manifest) == expected_sha and sha(parent) == PARENT, "Frozen cohort or parent SHA256 changed")
    cohort = load(manifest)
    require(cohort["schema"] == SCHEMA and cohort["role"] == "train" and cohort["parent_sha256"] == PARENT and
            cohort["horizon_native_ticks"] == HORIZON, "Wrong signed protocol for native direction safety")
    minimum_groups = cohort.get("minimum_mixed_source_groups", 2)
    compare_prior = cohort.get("compare_direction_prior", False)
    require(type(minimum_groups) is int and minimum_groups >= 2 and type(compare_prior) is bool,
            "Invalid frozen development gate or prior comparison")
    data = [verify_binding(r, manifest.parent) for r in cohort["rows"]]
    references = [row["reference_sha256"] for row in data if row["reference_sha256"] is not None]
    require(len({(r["group"], r["tick"]) for r in data}) == len(data) and
            len({r["camera"] for r in data}) == len(data) and len({r["prefix_sha256"] for r in data}) == len(data) and
            len(set(references)) == len(references),
            "Duplicate source snapshot, camera or original input tape in the cohort")
    groups = {r["group"] for r in data}
    mixed = {r["group"] for r in data if r["miss"].any() and not r["miss"].all()}
    result = dict(schema=SCHEMA, manifest_sha256=expected_sha, parent_sha256=PARENT,
                  admitted_source_groups=sorted(groups), mixed_source_groups=sorted(mixed),
                  admitted_snapshots=len(data), qualified_native_labels=9 * len(data),
                  native_miss_labels=sum(int(r["miss"].sum()) for r in data),
                  delayed_native_miss_labels=sum(b["first_native_miss_relative_tick"] is not None and
                                                 b["first_native_miss_relative_tick"] > HORIZON
                                                 for r in data for b in r["followup"]),
                  source_outcomes=[dict(seed=r["seed"], source_group=r["group"], native_tick=r["tick"],
                                        camera_sha256=r["camera"], directions=r["followup"],
                                        reference_miss_lookback=r["reference_miss_lookback"],
                                        actual_reference_first_miss=r["actual_reference_first_miss"]) for r in data],
                  horizon_native_ticks=HORIZON, hazard_bin_ticks=BIN, steps_per_fold=STEPS,
                  method="Frozen gray/diff features plus true RGB HUD, group-balanced discrete-time hazard; "
                         "leave one original credit out, score safe-vs-miss ranking within each snapshot.",
                  fit_performed=False, runtime_policy_exported=False)
    if len(mixed) >= minimum_groups:
        result.update(evaluate_cohort(data, parent, compare_prior), fit_performed=True, status="offline_grouped_fit")
    else:
        result.update(status="insufficient_independent_mixed_sources", required_mixed_source_groups=minimum_groups)
    contact = [dict(original_source_group=r["group"], **r["contact"]) for r in data if r["contact"]]
    if contact:
        result["contact_timed_sources"] = contact
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "folds"}, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--parent", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    run(args.manifest, args.manifest_sha256, args.parent, args.output)


if __name__ == "__main__":
    main()
