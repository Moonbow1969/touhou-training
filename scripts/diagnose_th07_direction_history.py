"""Compare exact adjacent and longer original image histories on matching TRAIN folds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.fit_th07_stage1_movement_head import encode
from scripts.score_th07_direction_snapshot import decisions
from scripts.th07_retail_fragment_intake import FRAME, PARENT, require, sha
from scripts.train_th07_direction_safety import (
    GRAY_BYTES, HORIZON, ORIGINAL_CAMERA_BYTES, SCHEMA, SEED, calibration, fold_fit, load,
    paired_source_interval, pair_rank, verify_binding,
)


LAGS = (4, 12, 28)
WEIGHTS = (.50, .30, .20)
MIN_ORIGINAL_SOURCES = 8
MIN_MIXED_SOURCES = 3


def read_images(tape_path, rows, start_tick, end_tick):
    offsets = {row["tick"]: (index, row) for index, row in enumerate(rows) if row["kind"] == 1}
    images = []
    with tape_path.open("rb") as tape:
        for tick in range(start_tick, end_tick + 1, 4):
            if tick not in offsets:
                raise ValueError(f"Missing original decision camera at t{tick}")
            index, row = offsets[tick]
            tape.seek(index * ORIGINAL_CAMERA_BYTES)
            image = tape.read(ORIGINAL_CAMERA_BYTES)
            require(len(image) == ORIGINAL_CAMERA_BYTES and hashlib.sha256(image).hexdigest() == row["camera_sha256"],
                    f"Original context camera digest changed at t{tick}")
            images.append((row, image))
    return images


def original_history(study, observed):
    reference = decisions(study / "source/decisions.ndjson")
    origin = reference[0]["tick"]
    end = observed["tick"]
    start = end - max(LAGS)
    if start < origin:
        checkpoint = study / "prefix/original-gray-hud.bin"
        if not checkpoint.is_file():
            raise ValueError("Pre-anchor original camera tape did not retain the full 28-tick history")
        images = read_images(checkpoint, decisions(study / "prefix/decisions.ndjson"), start, origin - 4)
    else:
        images = []
    images += read_images(study / "source/original-gray-hud.bin", reference, max(start, origin), end)
    require([row["tick"] for row, _ in images] == list(range(start, end + 1, 4)) and
            all(b["index"] == a["index"] + 1 and b["camera_ns"] > a["camera_ns"]
                for (a, _), (b, _) in zip(images[:-1], images[1:], strict=True)),
            "Pre-intervention history is not one contiguous original camera sequence")
    require(images[-1][0]["camera_sha256"] == observed["camera"] and
            images[-1][1][:GRAY_BYTES] == observed["x"][0].tobytes(), "Original history differs at the intervention camera")
    gray = {row["tick"]: np.frombuffer(image[:GRAY_BYTES], np.uint8).reshape(FRAME) for row, image in images}
    current = gray[end]
    pairs = np.stack([np.stack((current, np.abs(current.astype(np.int16) - gray[end - lag]).astype(np.uint8))) for lag in LAGS])
    require(np.array_equal(pairs[0], observed["x"]), "Lag-4 original history differs from the adjacent condition")
    proof = dict(current_native_tick=end, history_start_native_tick=start,
                 contiguous_camera_count=len(images), lag_camera_sha256={str(lag): images[-1-lag//4][0]["camera_sha256"] for lag in LAGS})
    return pairs, proof


def history_comparison(rows, parent):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    policy = torch.jit.load(str(parent), map_location="cpu").eval()
    images = np.stack([row["history"] for row in rows])
    visual, parity = encode(policy, images.reshape(-1, 2, *FRAME), "cpu")
    visual = visual.reshape(len(rows), len(LAGS), -1)
    with torch.inference_mode():
        rgb = torch.from_numpy(np.stack([r["hud"] for r in rows])).float()/255
        hud = F.adaptive_avg_pool2d(rgb, (4, 8)).flatten(1)
        history = (visual * torch.tensor(WEIGHTS).view(1, -1, 1)).sum(1)
        adjacent = torch.cat((visual[:, 0], hud), dim=1)
        context = torch.cat((history, hud), dim=1)
        parent_logits = policy(torch.from_numpy(images[:, 0]).float()/255)[0].numpy()
    require(context.shape == adjacent.shape, "History comparator changed the fitted capacity")
    group = np.array([r["group"] for r in rows])
    miss = np.stack([r["miss"] for r in rows])
    ticks = torch.from_numpy(np.stack([r["duration"] for r in rows]))
    observable = torch.from_numpy(miss)
    methods = {"adjacent": adjacent, "history": context, "direction_prior": torch.zeros_like(adjacent[:, :1])}
    scores = []
    for state in sorted(set(group.tolist())):
        train, test = np.flatnonzero(group != state), np.flatnonzero(group == state)
        source = dict(source_group=state, training_groups=sorted(set(group[train].tolist())),
                      source_seeds=[rows[j]["seed"] for j in test],
                      frozen_parent_pair_accuracy=[pair_rank(parent_logits[j], miss[j]) for j in test], methods={})
        for name, features in methods.items():
            risk, _, model = fold_fit(features, observable, ticks, group, train, test)
            ranks = [pair_rank(-prediction, miss[j]) for prediction, j in zip(risk, test, strict=True)]
            evaluable = [rank for rank in ranks if rank is not None]
            source["methods"][name] = dict(pair_accuracy=float(np.mean(evaluable)) if evaluable else None,
                                            risks_by_source=risk.tolist(), h64_calibration=calibration(risk, miss[test]), **model)
        scores.append(source)
    mixed = [case for case in scores if case["methods"]["history"]["pair_accuracy"] is not None]
    macro = {name: float(np.mean([r["methods"][name]["pair_accuracy"] for r in mixed])) for name in methods}
    calibration_macro = {name: {key: float(np.mean([r["methods"][name]["h64_calibration"][key] for r in scores]))
                                for key in ("brier", "negative_log_likelihood")} for name in methods}
    comparison = dict(folds=scores, macro_pair_accuracy=macro, macro_h64_calibration=calibration_macro,
                      features_per_visual_model=context.shape[-1], max_frozen_representation_error=parity,
                      mixed_originals=len(mixed))
    if len(mixed) >= MIN_ORIGINAL_SOURCES:
        comparison["paired_source_history_minus_adjacent"] = paired_source_interval(
            [r["methods"]["history"]["pair_accuracy"] - r["methods"]["adjacent"]["pair_accuracy"] for r in mixed])
    return comparison


def run(manifest, expected_sha, parent, output):
    require(sha(manifest) == expected_sha and sha(parent) == PARENT, "Frozen original TRAIN cohort or parent changed")
    plan = load(manifest)
    require(plan["schema"] == SCHEMA and plan["role"] == "train" and plan["parent_sha256"] == PARENT and
            plan["horizon_native_ticks"] == HORIZON, "History study needs an admitted original TRAIN cohort")
    rows, audit, seen = [], [], set()
    for enrollment in plan["rows"]:
        study = (manifest.parent / enrollment["study"]).resolve(strict=True)
        observed = verify_binding(enrollment, manifest.parent)
        identifier = observed["group"]
        require(identifier not in seen, "This history diagnostic compares one state per original TRAIN source")
        seen.add(identifier)
        record = dict(seed=observed["seed"], source_group=identifier,
                      mixed=bool(observed["miss"].any() and not observed["miss"].all()))
        try:
            observed["history"], proof = original_history(study, observed)
        except (OSError, ValueError, KeyError) as error:
            audit.append(dict(**record, included=False, reason=str(error)))
            continue
        rows.append(observed)
        audit.append(dict(**record, included=True, **proof))
    report = dict(schema="th07-native-direction-history-v1", manifest_sha256=expected_sha,
                  native_lags=list(LAGS), feature_pooling_weights=list(WEIGHTS),
                  cohort_originals=len(seen), eligible_originals=len(rows), mixed_originals=sum(r["included"] and r["mixed"] for r in audit),
                  required_originals=MIN_ORIGINAL_SOURCES, required_mixed_originals=MIN_MIXED_SOURCES,
                  audit=audit, fit_performed=False)
    if len(rows) >= MIN_ORIGINAL_SOURCES and report["mixed_originals"] >= MIN_MIXED_SOURCES:
        report.update(history_comparison(rows, parent), fit_performed=True, status="offline_matched_history_fit")
    else:
        report["status"] = "awaiting_enough_independent_original_history"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("folds", "audit")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.manifest, args.manifest_sha256, args.parent, args.output)
