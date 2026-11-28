"""Package genuine visible TH07 TRAIN stock icons from already sealed original credits."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from scripts.audit_th07_visible_stock import SHOTS, STOCK_RECT, star_counts
from scripts.th07_retail_fragment_intake import PARENT, require, sha


COHORTS = {
    "letty-nonspell2": "th07-letty-nonspell2-train",
    "letty-nonspell2-extension": "th07-letty-nonspell2-extension",
    "letty-final": "th07-letty-final-spell-train",
    "letty-final-extension": "th07-letty-final-spell-extension",
    "practice": "th07-practice-actor-train",
    "cold-normal": None,
}
STATES = {(spares, bombs) for spares in range(3) for bombs in range(4)}
HUD_LABEL_SCORE = .86
RUNTIME_RECT = (496, 96, 624, 128)


def read(path):
    return json.loads(path.read_bytes())


def rgb_original(path):
    with Image.open(path) as image:
        screen = np.asarray(image.convert("RGB"))
    require(screen.shape[0] >= 480 and screen.shape[1] >= 640, "Missing genuine 640×480 original viewport")
    return screen[:480, :640]


def text_feature(rgb):
    image = Image.fromarray(rgb[93:130, 429:485]).convert("L")
    feature = (np.asarray(image, dtype=float) - np.asarray(image.filter(ImageFilter.GaussianBlur(1.)), dtype=float)).ravel()
    return feature / max(1., np.linalg.norm(feature))


def crisp_labels(values, strengths):
    return all(all(n >= 32 for n in row[:count]) and all(n <= 8 for n in row[count:])
               for count, row in zip(values, strengths, strict=True))


def images(folder):
    yield from sorted(folder.glob("original-spell-*.png"))
    for name in ("original-stage.png", "full-opening.png"):
        path = folder / name
        if path.is_file():
            yield path


def seal(output, archives, intake, cold, reference):
    references = [reference / f"readback-root-{i:02d}.png" for i in SHOTS]
    anchors = np.stack([text_feature(rgb_original(path)) for path in references])
    rows, stack = [], []
    distinct = defaultdict(set)
    credits = defaultdict(set)
    skipped = Counter()
    x0, y0, x1, y1 = STOCK_RECT
    for cohort, directory in COHORTS.items():
        stage = intake / cohort
        ledger = stage / "intake-index.json"
        records = read(ledger)
        require(records["complete"] is True, f"Original TRAIN role ledger is incomplete for {cohort}")
        ledger_sha = sha(ledger)
        for row in records["rows"]:
            if row.get("role") != "train" or "receipt" not in row:
                continue
            seed = row["seed"]
            folder = archives / directory / "raw" / str(seed) if directory else cold / f"{seed}-parent"
            finish = folder / "finished-game.json"
            if not finish.is_file():
                skipped["missing_complete_original"] += 1
                continue
            receipt = stage / row["receipt"]
            source, normalized = read(finish), read(receipt)
            require(source["role"] == normalized["role"] == "train" and source["seed"] == normalized["seed"] == seed
                    and source.get("policy_sha256", source["sha256"]) == normalized["policy_sha256"] == PARENT
                    and sha(receipt) == row["receipt_sha256"] and normalized["endpoint_sha256"] == sha(finish),
                    f"Original physical TRAIN provenance changed for {seed}")
            for path in images(folder):
                rgb = rgb_original(path)
                score = float((anchors @ text_feature(rgb)).max())
                if score < HUD_LABEL_SCORE:
                    skipped["no_clear_fixed_gameplay_hud_labels"] += 1
                    continue
                label, strengths = star_counts(rgb)
                if tuple(label) not in STATES or not crisp_labels(label, strengths):
                    skipped["ambiguous_or_out_of_scope_visible_stock"] += 1
                    continue
                patch = rgb[y0:y1, x0:x1].copy()
                digest = sha256(patch.tobytes()).hexdigest()
                key = tuple(label)
                distinct[key].add(digest)
                credits[key].add(seed)
                stack.append(patch)
                rows.append(dict(row_index=len(rows), role="train", seed=seed, source_cohort=cohort,
                                 original_screenshot=path.resolve().as_posix(), original_screenshot_sha256=sha(path),
                                 source_normalized_receipt_sha256=sha(receipt), original_role_ledger_sha256=ledger_sha,
                                 original_endpoint_sha256=sha(finish), actual_displayed_spares=label[0],
                                 actual_displayed_bombs=label[1], raw_rgb_hud_sha256=digest,
                                 original_visual_star_color_pixels=strengths, original_hud_text_anchor_score=score,
                                 source_four_tick_qualified=bool(normalized["qualified"])))
    require(set(distinct) == STATES and len({row["seed"] for row in rows}) >= 20,
            "Genuine archived stock corpus does not cover the intended resource states across TRAIN credits")
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "true-visible-hud-train.npz"
    with dataset.open("xb") as destination:
        np.savez_compressed(destination, rgb=np.stack(stack),
                            labels=np.asarray([[row["actual_displayed_spares"], row["actual_displayed_bombs"]] for row in rows],
                                              dtype=np.uint8),
                            seeds=np.asarray([row["seed"] for row in rows], dtype=np.int64))
    manifest = dict(
        schema="TH07 genuine original visible HUD TRAIN warm-start v1", source_roles=["train"], level="Normal",
        native_policy_sha256=PARENT, rgb_xyxy_half_open=STOCK_RECT, original_game_window_xywh=[0, 0, 640, 480],
        dataset_file=dataset.name, dataset_sha256=sha(dataset), images=len(rows),
        original_credit_ids=len({row["seed"] for row in rows}),
        distinct_hud_rgb_arrays=len(set.union(*distinct.values())), skipped=dict(skipped),
        engineering_render_anchors_for_gameplay_gate_only=[sha(path) for path in references],
        rectangle_labels=["visible_spares", "visible_bombs"],
        class_counts={f"{s}/{b}": dict(
            examples=sum((row["actual_displayed_spares"], row["actual_displayed_bombs"]) == (s,b) for row in rows),
            physical_credit_ids=len(credits[s,b]), distinct_rgb_arrays=len(distinct[s,b])) for s,b in sorted(STATES)},
        labels_derived_from="Original rendered contiguous visible star glyphs. Original native stock never supplies a training label.",
        dependence=("Credits remain grouped by seed in the package. Different credits can render the same exact HUD crop, "
                    "so credit separation alone cannot establish palette or display-geometry transfer."),
        rows=rows,
    )
    path = output / "train-manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("images", "original_credit_ids", "distinct_hud_rgb_arrays", "class_counts")}),
          sha(path))


def runtime_dataset(original_directory, output):
    manifest_path = original_directory / "train-manifest.json"
    manifest = read(manifest_path)
    original = original_directory / manifest["dataset_file"]
    require(sha(original) == manifest["dataset_sha256"] and manifest["source_roles"] == ["train"],
            "Original visible RGB corpus changed or has the wrong allocation")
    frames, labels, seeds = [], [], []
    x0, y0, x1, y1 = RUNTIME_RECT
    for row in manifest["rows"]:
        path = Path(row["original_screenshot"])
        require(row["role"] == "train" and sha(path) == row["original_screenshot_sha256"],
                "Runtime RGB source must remain an original TRAIN image")
        raw = rgb_original(path)[y0:y1, x0:x1].astype(np.uint16)
        frame = ((raw.reshape(16, 2, 64, 2, 3).sum(axis=(1, 3)) + 2) // 4).astype(np.uint8)
        frames.append(frame.transpose(2, 0, 1).copy())
        labels.append([row["actual_displayed_spares"], row["actual_displayed_bombs"]])
        seeds.append(row["seed"])
    with np.load(original, allow_pickle=False) as source:
        require(np.array_equal(source["labels"], labels) and np.array_equal(source["seeds"], seeds),
                "Runtime crops must preserve original visible labels and credit grouping")
    windows = np.stack(frames)
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "runtime-visible-hud-train.npz"
    with dataset.open("xb") as destination:
        np.savez_compressed(destination, rgb=windows, labels=np.asarray(labels, dtype=np.uint8),
                            seeds=np.asarray(seeds, dtype=np.int64))
    receipt = dict(
        role="train", runtime_rgb_rect_xyxy=list(RUNTIME_RECT),
        integer_box_reduction="Each RGB channel, per 2x2 spatial tile: (pixel_sum+2)//4.",
        input_layout="NCHW", rgb_dtype="uint8", rgb_shape=list(windows.shape), runtime_dataset_sha256=sha(dataset),
        original_full_resolution_crop_dataset_sha256=sha(original), source_manifest_sha256=sha(manifest_path),
        original_credit_ids=len(set(seeds)), distinct_runtime_rgb_arrays=len({image.tobytes() for image in windows}),
    )
    report = output / "runtime-visible-hud-train.json"
    report.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    assemble = commands.add_parser("seal")
    for name in ("output", "archives", "intake", "cold", "reference"):
        assemble.add_argument(name, type=Path)
    runtime = commands.add_parser("runtime")
    runtime.add_argument("original_directory", type=Path)
    runtime.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.command == "seal":
        seal(args.output, args.archives, args.intake, args.cold, args.reference)
    else:
        runtime_dataset(args.original_directory, args.output)
