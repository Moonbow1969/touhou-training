"""Audit real replay display ages and compare matched train-age by eval-age residuals."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import tarfile

import numpy as np
import torch
from torch.nn import functional as F

from scripts.fit_th07_stage1_movement_head import encode
from scripts.score_th07_paired_camera import GRAY, META, SLOT, digest, load, pair_image, write_report
from scripts.score_th07_paired_replay_fixture import table
from scripts.th07_retail_bank import read_json, training_stages
from scripts.th07_retail_fragment_intake import FRAME, GAME, PARENT, require, sha


SCHEMA = "th07-replay-camera-age-diagnostic-v1"
AGES = (0, 1, 2)
MODES = ("legacy", "age_0", "age_1", "age_2")
TRAIN_AUTHOR_IDS = (1, 2, 3, 9, 11, 12, 13, 14)
HEADS = ("movement", "focus")
HEAD_SLICES = (slice(0, 9), slice(9, 11))
RIDGE = .03


def authenticated_stage(author, base, plan):
    study, source = (base / author[key] for key in ("bank_study", "bank_source"))
    bank_sha = author["bank_index_sha256"]
    index = read_json(study / "index.json", bank_sha)
    roster = read_json(study / "protocol.json", index["protocol_sha256"])
    identity, = [r for r in roster["roles"] if r["id"] == author["source_id"]]
    require(identity["role"] == plan["source_role"] == "train" and identity["author"] == plan["author"] and
            identity["original_sha256"] == plan["replay_sha256"] and plan["source_id"] == author["source_id"],
            "Age case is not the enrolled original TRAIN replay author")
    return next(s for s in training_stages(study, source, bank_sha, stage_number=1, optimizer_cap=False)
                if s.source_id == author["source_id"])


def archive_binding(path, expected_sha, files):
    require(sha(path) == expected_sha, "Original age replay archive changed")
    pending = dict(files)
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            actual = pending.pop(member.name, None)
            if actual is not None:
                require(member.isfile(), f"Original capture is not an archived file: {member.name}")
                with archive.extractfile(member) as source:
                    require(hashlib.file_digest(source, "sha256").hexdigest() == sha(actual), f"Original replay member changed: {member.name}")
    require(not pending, "Archived replay age witness is incomplete")


def server_order(raw):
    binding, = table(raw / "drawable-binding.csv")
    ack = [int(x) for x in (raw / "armed.ack").read_text(encoding="ascii").strip().split(",")]
    require(binding["arm_tick"] == ack[0], "Original arm witness does not match its drawable")
    blits, reads, armed = [], {}, False
    for row in table(raw / "traffic.csv"):
        reader = row["client"] == binding["reader_client"] and row["kind"] == 1 and row["window"] == binding["target"]
        if reader and (row["width"], row["height"], row["client_seq"]) == (2, 1, ack[3]):
            require(not armed, "Duplicate original display arm")
            armed = True
        if not armed:
            continue
        if row["kind"] == 2 and row["width"] == 640 and row["height"] >= 480:
            require((row["client"], row["window"], row["source_segment_or_serial"]) ==
                    (binding["client"], binding["child"], binding["segment"]), "Different original framebuffer writer")
            if not blits:
                require(row["client_seq"] == binding["first_request"], "Original display ordinal zero changed")
            blits.append(row["client_seq"])
        if reader and (row["width"], row["height"]) == (640, 464):
            require(row["client_seq"] not in reads and blits, "Original read has no unique framebuffer write")
            reads[row["client_seq"]] = len(blits) - 1
    return blits, reads


def age_slots(raw, report, native, signed_words):
    blits, reads = server_order(raw)
    recorded = {event["ordinal"]: event for event in report["events"]}
    require(len(recorded) == report["committed_images"] == len(report["events"]), "Repeated reported framebuffer ordinal")
    original = {}
    for path in sorted(raw.glob("slot-*.bin")):
        actual = path.read_bytes()
        require(len(actual) == SLOT, "Malformed original display slot")
        header = META.unpack_from(actual)
        ordinal, _, render, read = header[:4]
        stamp = int(path.with_suffix(".published").read_text(encoding="ascii"))
        require(ordinal == int(path.stem.split("-")[1]) and reads[read] == ordinal and blits[ordinal] == render and
                0 < header[16] <= header[17] <= header[18] <= stamp and ordinal not in original,
                "Original slot publication or X-server write order did not reproduce")
        before, after = header[4:9], header[9:14]
        t = before[0] if before[4] == after[4] == 1 and before[0] == after[0] and before[1] == after[1] == 1 else None
        if t is not None:
            require(2 <= t <= len(signed_words) and
                    (before[2], before[3]) == (after[2], after[3]) == (signed_words[t-1], signed_words[t-2]),
                    "Original replay input disagrees with the read-age bracket")
            if t in native:
                require((before[2], before[3]) == (native[t]["word"], native[t]["previous"]),
                        "Independent native readback contradicts the original image bracket")
        gray = np.frombuffer(actual[META.size:META.size+GRAY], np.uint8).reshape(FRAME)
        receipt = recorded[ordinal]
        require((receipt["verified_equal_read_tick"], receipt["published_ns"], receipt["gray_sha256"]) ==
                (t, stamp, digest(gray)), "Raw display slot and independently scored age disagree")
        original[ordinal] = (t if t in native else None, stamp, gray)
    require(set(original) == set(recorded), "Original committed framebuffer set changed")
    return original


def window_data(enrollment, base, stage, original_replay_sha, producer=None):
    directory = (base / enrollment["directory"]).resolve(strict=True)
    registration = directory / enrollment.get("registration", "registration.json")
    report_path = directory / enrollment.get("receipt", "age-calibration.json")
    require(sha(registration) == enrollment["registration_sha256"] and sha(report_path) == enrollment["receipt_sha256"],
            "Frozen replay age enrollment or qualifier changed")
    plan, report = load(registration), load(report_path)
    require(plan["role"] == "engineering" and plan["source_role"] == report["source_role"] == "train" and
            plan["source_id"] == stage.source_id and plan["author"] == stage.author and plan["executable_sha256"] == GAME and
            plan["replay_sha256"] == original_replay_sha and
            report["registration_sha256"] == enrollment["registration_sha256"], "Wrong original role or age result scope")
    raw = directory / enrollment.get("raw_directory", "capture/raw/replay")
    member = enrollment.get("archive_raw_prefix", "raw/replay/")
    files = {enrollment.get("archive_registration", "registration.json"): registration}
    names = ("legacy.csv", "legacy-gray.bin", "native-ticks.csv", "drawable-binding.csv", "armed.ack", "traffic.csv")
    files.update({member + name: raw / name for name in names})
    for path in raw.glob("slot-*.bin"):
        files.update({member + path.name: path, member + path.with_suffix(".published").name: path.with_suffix(".published")})
    archive_binding(directory / enrollment["archive"], enrollment["archive_sha256"], files)

    native_rows = table(raw / "native-ticks.csv")
    native = {row["tick"]: row for row in native_rows}
    require(len(native) == len(native_rows), "Repeated original native clock")
    for t, row in native.items():
        require(2 <= t <= len(stage.replay_words) and row["stage"] == 1 and row["flags"] == 12 and
                row["cursor"] == row["base"] + 44 + 4*t and row["word"] == stage.replay_words[t-1] and
                row["previous"] == stage.replay_words[t-2], "Incorrect native playback mode or signed word chronology")
    legacy = table(raw / "legacy.csv")
    gray = np.fromfile(raw / "legacy-gray.bin", np.uint8).reshape(-1, *FRAME)
    old = {row["tick"]: (row, frame) for row, frame in zip(legacy, gray, strict=True)}
    require(len(legacy) == len(old), "Duplicate original legacy camera")
    slots = age_slots(raw, report, native, stage.replay_words)
    labels = {int(t): act for t, act in zip(stage.native_tick, stage.actions, strict=True)}
    enrolled = enrollment["target_ticks"]
    require(enrolled and len(enrolled) == report["registered_targets"] and
            enrolled == list(range(enrolled[0], enrolled[-1]+1, 4)) and
            [r["tick"] for r in report["rows"]] == [enrolled[0]-4, *enrolled], "Original registered age window changed")
    folder = raw.name
    registered = plan.get("paired_windows", [{"folder": folder, "first": plan["first"], "last": plan["last"]}])
    require({"folder": folder, "first": enrolled[0], "last": enrolled[-1]} in registered,
            "Age windows differ from the signed original range")
    images = {mode: {} for mode in MODES}
    unknown = {mode: {} for mode in MODES}
    next_words = {}
    for claim in report["rows"]:
        t = claim["tick"]
        if not claim["available"]:
            require(t not in old or not all(k in native for k in range(t,t+5)), "Incomplete status has a complete original observation")
            for mode in MODES:
                unknown[mode][t] = "missing_original_legacy_or_native_evidence"
            continue
        line, frame = old[t]
        deadline = min(line["end_ns"], native[t]["last_sample_begin_ns"])
        require(line["stage"] == 1 and line["flags"] == 12 and line["cursor"] == line["base"] + 44 + 4*t and
                (line["now"], line["previous"]) == (native[t]["word"], native[t]["previous"]) and
                line["begin_ns"] <= line["end_ns"] <= line["after_ns"] < native[t+1]["first_sample_begin_ns"] and
                digest(frame) == claim["legacy_sha256"] and line["end_ns"] == claim["legacy_end_ns"] and
                native[t]["last_sample_begin_ns"] == claim["last_before_consume_ns"] and
                [native[k]["word"] for k in range(t+1,t+5)] == claim["next_four"], "Original camera clock or future native labels changed")
        images["legacy"][t] = frame
        next_words[t] = claim["next_four"]
        for age, mode in zip(AGES, MODES[1:], strict=True):
            available = [ordinal for ordinal, (tick, stamp, _) in slots.items() if tick == t-age and stamp <= deadline]
            available.sort()
            reported = claim["read_age"][age]
            if len(available) != 1:
                reason = "multiple" if available else "missing"
                require(reported == dict(available=False, reason=reason, qualified_ordinals=available), "Original age ambiguity changed")
                unknown[mode][t] = reason
                continue
            ordinal, = available
            newer = slots[ordinal][2]
            require(reported == dict(available=True, ordinal=ordinal, gray_sha256=digest(newer),
                                     same_as_legacy=np.array_equal(newer, frame)), "Original eligible age-selected camera changed")
            images[mode][t] = newer
    context = {mode: {t: pair_image(frames[t], frames[t-4]) for t in enrolled if t in frames and t-4 in frames and t in labels}
               for mode, frames in images.items()}
    available = {mode: sum(t in frames for t in enrolled) for mode, frames in images.items()}
    preliminary = [
        t for t in enrolled if all(t in images[mode] and t-4 in images[mode] for mode in ("legacy", "age_1", "age_2"))
    ]
    if producer is not None:
        require((producer["registration_sha256"], producer["age_report_sha256"], producer["raw_source_sha256"]) ==
                (enrollment["registration_sha256"], enrollment["receipt_sha256"], enrollment["archive_sha256"]) and
                producer["replay_sha256"] == original_replay_sha and
                producer["legacy_gray_sha256"] == sha(raw / "legacy-gray.bin") and
                producer["native_ticks_sha256"] == sha(raw / "native-ticks.csv") and
                producer["targets"] == [t for t in enrolled if all(t in images[m] for m in ("legacy", "age_1", "age_2"))] and
                [r["tick"] for r in producer["eligible"]] == preliminary, "Signed producer and independent replay cohort differ")
        for result in producer["eligible"]:
            t = result["tick"]
            for mode, key in (("legacy", "legacy"), ("age_1", "age1"), ("age_2", "age2")):
                require(result[key + "_sha256"] == [digest(images[mode][k]) for k in (t-4, t)],
                        "Signed producer and independent replay images differ")
            require(result["next_native_words"] == next_words[t], "Signed producer and independent future words differ")
    stats = dict(window=enrollment["name"], enrolled_targets=len(enrolled), frame_coverage=available,
                 signed_context_coverage={mode: len(rows) for mode, rows in context.items()},
                 unavailable_original_frames=unknown, lost_signed_label_ticks=[t for t in enrolled if t not in labels],
                 physically_common_three_histories=len(preliminary),
                 originally_signed_common_three_histories=sum(t in labels for t in preliminary),
                 alternate_next_input_only=report["eligibility"]["next_input_only"],
                 physical_archive_sha256=enrollment["archive_sha256"], receipt_sha256=enrollment["receipt_sha256"])
    return context, labels, stats


def author_inputs(author, base, producer):
    first = author["windows"][0]
    directory = base / first["directory"]
    initial_path = directory / first.get("registration", "registration.json")
    require(sha(initial_path) == first["registration_sha256"], "Original replay age case changed")
    original = load(initial_path)
    stage = authenticated_stage(author, base, original)
    matrices, labels, reports = {mode: {} for mode in MODES}, {}, []
    assigned = set()
    for window in author["windows"]:
        targets = set(window["target_ticks"])
        require(not assigned.intersection(targets), "Repeated decision target in one original author")
        assigned.update(targets)
        physical = producer[(author["source_id"], window["name"])] if producer else None
        frames, signed, audit = window_data(window, base, stage, original["replay_sha256"], physical)
        for mode in MODES:
            matrices[mode].update(frames[mode])
        labels.update({t: value for t, value in signed.items() if t in targets})
        reports.append(audit)
    return dict(source_id=stage.source_id, author=stage.author, images=matrices, labels=labels,
                windows=reports, original_label_targets=len(labels))


def current_logits(actor, camera):
    features, parity = encode(actor, camera, "cpu")
    with torch.inference_mode():
        output = [actor(batch.float()/255)[:2] for batch in torch.from_numpy(camera).split(128)]
        native = torch.cat([torch.cat(heads, 1) for heads in output])
        require(native.shape == (len(camera), 11), "Frozen original movement/Focus dimensions changed")
    return dict(features=features.double(), parent=native.double(), frozen_encoder_parity=parity)


def identical_residual(groups):
    x = torch.cat([r["features"] for r in groups])
    parent = torch.cat([r["parent"] for r in groups])
    y = torch.cat([r["labels"] for r in groups])
    author_balanced = torch.cat([torch.full((len(r["labels"]),), 1/len(r["labels"]), dtype=torch.float64) for r in groups])
    author_balanced /= author_balanced.sum()
    mean = (x * author_balanced[:, None]).sum(0)
    scale = ((x - mean).square() * author_balanced[:, None]).sum(0).sqrt().clamp_min(.05)
    z = (x - mean) / scale
    weight = torch.zeros((z.shape[1], 11), dtype=torch.float64, requires_grad=True)
    offset = torch.zeros(11, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, offset], max_iter=80, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-9, tolerance_change=1e-12)
    history = []

    def objective():
        optimizer.zero_grad()
        predicted = parent + z @ weight + offset
        ce = sum((author_balanced * F.cross_entropy(predicted[:, section], y[:, i], reduction="none")).sum()
                 for i, section in enumerate(HEAD_SLICES)) / len(HEADS)
        loss = ce + RIDGE * weight.square().sum() / 2
        loss.backward()
        history.append(float(loss.detach()))
        return loss

    optimizer.step(objective)
    require(bool(torch.isfinite(weight).all() and torch.isfinite(offset).all()) and history[-1] <= history[0] + 1e-10,
            "Matched replay residual optimization did not converge")
    return mean, scale, weight.detach(), offset.detach(), dict(first_loss=history[0], final_loss=history[-1], evaluations=len(history))


def eval_views(groups, pair):
    folds = []
    for idx, held in enumerate(groups):
        train = [row for i, row in enumerate(groups) if i != idx]
        cells, diagnostics = {}, {}
        for train_mode in pair:
            mu, sigma, w, bias, fit_info = identical_residual([r["mode"][train_mode] for r in train])
            diagnostics[train_mode] = fit_info
            cells[train_mode] = {}
            for eval_mode in pair:
                r = held["mode"][eval_mode]
                logits = r["parent"] + ((r["features"] - mu) / sigma) @ w + bias
                cells[train_mode][eval_mode] = {head: dict(parent_nll=float(F.cross_entropy(r["parent"][:, section], r["labels"][:, j])),
                                                          fitted_nll=float(F.cross_entropy(logits[:, section], r["labels"][:, j])))
                                               for j, (head, section) in enumerate(zip(HEADS, HEAD_SLICES, strict=True))}
        folds.append(dict(author=held["author"], original_source_id=held["source_id"], target_ticks=held["target_ticks"],
                          trained_on=[r["source_id"] for r in train], train_to_eval=cells, residual_fits=diagnostics))
    scores = {a: {b: {head: {metric: float(np.mean([r["train_to_eval"][a][b][head][metric] for r in folds]))
                                  for metric in ("parent_nll", "fitted_nll")} for head in HEADS} for b in pair} for a in pair}
    contrast = {}
    for head in HEADS:
        diagonal = float(np.mean([scores[mode][mode][head]["fitted_nll"] for mode in pair]))
        off = float(np.mean([scores[a][b][head]["fitted_nll"] for a in pair for b in pair if a != b]))
        by_author = []
        for fold in folds:
            values = fold["train_to_eval"]
            paired_diag = np.mean([values[mode][mode][head]["fitted_nll"] for mode in pair])
            paired_off = np.mean([values[a][b][head]["fitted_nll"] for a in pair for b in pair if a != b])
            by_author.append(float(paired_off - paired_diag))
        bootstrap = np.random.default_rng(187071).choice(by_author, size=(20000, len(by_author)), replace=True)
        contrast[head] = dict(diagonal_nll=diagonal, off_diagonal_nll=off, off_minus_diagonal=off-diagonal,
                              off_vs_diagonal_relative_pct=(off-diagonal)/diagonal*100,
                              off_minus_diagonal_author_bootstrap_interval=np.quantile(bootstrap.mean(1), [.025,.975]).tolist(),
                              authors_with_lower_matched_age_nll=sum(x > 0 for x in by_author),
                              per_author_off_minus_diagonal=by_author)
    return dict(folds=folds, author_macro=scores, diagonal_vs_off_diagonal=contrast)


def matched_panels(sources, actor, required):
    available_modes = [mode for mode in MODES if any(s["images"][mode] for s in sources)]
    omitted = [mode for mode in MODES if mode not in available_modes]
    panels = []
    primary = ("legacy", "age_1", "age_2")
    for pair in [primary, *combinations(available_modes, 2)]:
        keys = {row["source_id"]: sorted(set.intersection(*(set(row["images"][mode]) for mode in pair))) for row in sources}
        supported = sorted(seed for seed, ticks in keys.items() if ticks)
        same = {f"{a}_vs_{b}": sum(np.array_equal(row["images"][a][t], row["images"][b][t])
                                  for row in sources for t in keys[row["source_id"]]) for a,b in combinations(pair, 2)}
        counts = {head: np.bincount([int(row["labels"][t][j]) for row in sources for t in keys[row["source_id"]]],
                                    minlength=classes).tolist()
                  for j, (head, classes) in enumerate(zip(HEADS, (9, 2), strict=True))}
        panel = dict(modes=list(pair), primary=pair == primary, matched_targets=sum(map(len, keys.values())),
                     identical_input_tensors=same, original_target_class_counts=counts,
                     matched_targets_by_author={str(seed): len(ticks) for seed, ticks in keys.items()},
                     authors_with_pairs=supported, required_authors=list(required), fit_performed=False,
                     status="awaiting_eight_exact_authors")
        if supported == list(required):
            encoded = []
            for row in sources:
                ticks = keys[row["source_id"]]
                y = torch.from_numpy(np.stack([row["labels"][t][:2] for t in ticks])).long()
                require(torch.all((y >= 0) & (y < torch.tensor([9, 2]))), "Invalid original four-head teacher labels")
                by_mode = {mode: dict(**current_logits(actor, np.stack([row["images"][mode][t] for t in ticks])), labels=y) for mode in pair}
                encoded.append(dict(mode=by_mode, source_id=row["source_id"], author=row["author"], target_ticks=ticks))
            panel.update(eval_views(encoded, pair), fit_performed=True, status="matched_author_loo")
        panels.append(panel)
    return available_modes, omitted, panels


def frozen_producer(plan, base):
    if "producer_manifest" not in plan:
        return {}
    index, registry, archives = (read_json(base / plan[key]["path"], plan[key]["sha256"])
                                 for key in ("producer_manifest", "producer_registration", "producer_archives"))
    identities = {row["id"]: row for row in registry["frozen_arms"]}
    witnesses = {(row["author_id"], row["sha256"]) for row in archives["source_archives"]}
    records = {(row["source_id"], row["window"]): row for row in index["sources"]}
    require(index["complete"] and index["no_test_sources"] and not index["outstanding"] and archives["verified"] and
            registry["role"] == "engineering" and registry["human_source_role"] == "train" and
            set(identities) == set(TRAIN_AUTHOR_IDS) - {1} and
            len(records) == len(index["sources"]) == 2*len(TRAIN_AUTHOR_IDS), "Incomplete prospective age registry")
    for (source, _), row in records.items():
        require(row["source_role"] == "train" and (source, row["raw_source_sha256"]) in witnesses,
                "Replay is outside the frozen TRAIN source archives")
        if source != 1:
            prior = identities[source]
            require((row["author"], row["replay_sha256"], row["registration_sha256"], row["prior_source_audit_sha256"]) ==
                    (prior["author"], prior["replay_sha256"], prior["registration_sha256"], prior["before_role_sha256"]),
                    "Producer replay identity differs from its prior physical registration")
    return records


def run(args):
    require(sha(args.manifest) == args.manifest_sha256 and sha(args.parent) == PARENT, "Frozen age cohort or parent changed")
    plan = load(args.manifest)
    required = TRAIN_AUTHOR_IDS
    require(plan["schema"] == SCHEMA and plan["role"] == "engineering" and plan["source_role"] == "train" and
            plan["parent_sha256"] == PARENT and tuple(plan["comparison_author_ids"]) == required,
            "The camera-age comparison must preserve the same eight original TRAIN authors")
    ids = [r["source_id"] for r in plan["cases"]]
    require(len(ids) == len(set(ids)) and set(ids) <= set(required) and all(r["windows"] for r in plan["cases"]),
            "Duplicate or unregistered original replay in age study")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    producer = frozen_producer(plan, args.manifest.parent)
    sources = [author_inputs(row, args.manifest.parent, producer) for row in sorted(plan["cases"], key=lambda r: r["source_id"])]
    actor = torch.jit.load(str(args.parent), map_location="cpu").eval()
    active, absent, panels = matched_panels(sources, actor, required)
    result = dict(schema=SCHEMA, role="engineering", source_role="train", parent_sha256=PARENT,
                  manifest_sha256=args.manifest_sha256, max_native_read_ages=list(AGES),
                  timing_scope="same native read brackets and publication by both legacy completion and next input",
                  requires_signed_t_and_t_minus_4=True, identical_fit_ridge=RIDGE,
                  available_modes_with_at_least_one_exact_context=active, unobserved_modes=absent,
                  producer_manifest_sha256=plan.get("producer_manifest", {}).get("sha256"),
                  author_readiness=[{k: v for k, v in r.items() if k not in ("images", "labels")} for r in sources],
                  unavailable_author_ids=sorted(set(required)-set(ids)), matched_panels=panels,
                  successful_fits=sum(p["fit_performed"] for p in panels), optimizer_actor_exports=0)
    write_report(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "author_readiness"}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--parent", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    run(cli.parse_args())
