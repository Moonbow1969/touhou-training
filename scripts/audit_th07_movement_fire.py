"""Audit real TH07 Stage 1 movement and firing on frozen TRAIN sources."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.audit_th07_normal_letty_reach import SOURCE_SEEDS, features, load, match, related, write
from scripts.th07_retail_bank import direction, training_stages
from scripts.th07_retail_fragment_intake import PARENT, camera_rows, require, sha, slot_words, table


HUMAN_INDEX = "3178f7e13d71e636d01a9a3352bbf50a04bbb39d92231826977a16cc3fd754c3"
TRAIN_AUTHORS = (1, 2, 3, 9)
SEGMENTS = (0, 2000, 4000, 5900)
RELATIVE_TICKS = 384


def word_stats(words):
    n = len(words)
    if not n:
        return {"native_words": 0}
    shot = (words & 1) != 0
    moved = direction(words) != 4
    change = np.diff(direction(words)) != 0
    edges = np.where(np.diff(np.r_[False, ~shot, False].astype(np.int8)))[0]
    gaps = edges[1::2] - edges[::2]
    return dict(native_words=n, shooting=int(shot.sum()), focus=int(((words & 4) != 0).sum()),
                movement=int(moved.sum()), direction_changes=int(change.sum()), adjacent_words=len(change),
                bomb_key_word_ticks=int(((words & 2) != 0).sum()), no_fire=n-int(shot.sum()),
                no_fire_runs_at_least_24_ticks=int((gaps >= 24).sum()),
                longest_no_fire_run=int(gaps.max(initial=0)))


def summarize_actions(ticks, words, entry):
    phases = {f"{low}-{high-1}": word_stats(words[(ticks >= low) & (ticks < high)])
              for low, high in zip(SEGMENTS[:-1], SEGMENTS[1:], strict=True)}
    phases["5900+"] = word_stats(words[ticks >= 5900])
    phases["whole_recorded"] = word_stats(words)
    if entry is not None:
        phases[f"name_entry_first_{RELATIVE_TICKS}_ticks"] = word_stats(words[(ticks > entry) & (ticks <= entry + RELATIVE_TICKS)])
    return phases


def bank_context(study, archives, visual):
    index = load(study / "index.json")
    sources = {(row["source_id"], row["stage"]): row for row in index["stages"]}
    template_file = visual / "original-letty-camera-template.npz"
    template_receipt = visual / "camera-template-calibration.json"
    require(load(template_receipt)["template_sha256"] == sha(template_file), "Archived visual reference changed")
    with np.load(template_file, allow_pickle=False) as bank:
        templates = bank["name"], bank["tail"]
    stages = list(training_stages(study, archives, HUMAN_INDEX, stage_number=1, optimizer_cap=False))
    require(tuple(sorted(part.source_id for part in stages)) == TRAIN_AUTHORS,
            "Stage 1 author roster is outside the frozen training split")
    rows = []
    for part in stages:
        row = sources[part.source_id, 1]
        opening, terminal = part.camera_extent
        ticks = np.arange(opening + 1, terminal + 1)
        words = part.replay_words[ticks - 1]
        scores = match(features(part.images[:, 0]), templates)
        witness = related(scores, part.native_tick)
        entry = int(part.native_tick[witness[0]]) if len(witness) else None
        x, y = part.xy.T
        xy_groups = {}
        for start in (4000, 5900):
            useful = part.native_tick >= start
            xy_groups[str(start)] = dict(median_x=float(np.median(x[useful])), median_y=float(np.median(y[useful])),
                                         horizontal_spread_q10_q90=np.quantile(x[useful], [.1, .9]).tolist())
        rows.append(dict(source_id=part.source_id, author=part.author, role="train", shot="Reimu A", difficulty="Normal",
                         source_archive_sha256=row["sha256"], source_audit_sha256=row["source_audit_sha256"],
                         raw_camera_rows=part.camera_rows, replay_causal_four_tick_windows=len(part.actions),
                         native_camera_extent=list(part.camera_extent),
                         cameras_after_4000=int((part.native_tick >= 4000).sum()),
                         cameras_after_5900=int((part.native_tick >= 5900).sum()),
                         late_original_positions=xy_groups, sampled_native_letty_name_entry=entry,
                         confidence_at_name_entry=float(scores[witness[0]]) if len(witness) else None,
                         counts=summarize_actions(ticks, words, entry)))
    return rows, sha(template_receipt)


def normal_credit_context(release, credits, visual):
    indexed = visual / "results.json"
    source = visual / "resources.json"
    seen = load(indexed)
    resources = load(source)
    require(seen["role"] == "train" and resources["policy_sha256"] == PARENT
            and resources["source_release_sha256"] == sha(release)
            and resources["letty_witness_sha256"] == sha(indexed), "The archived parent releases disagree")
    by_seed = {item["seed"]: item for item in seen["rows"]}
    source_rows = {item["seed"]: item for item in resources["rows"]}
    require(tuple(sorted(by_seed)) == tuple(sorted(source_rows)) == SOURCE_SEEDS, "Frozen Normal TRAIN roster differs")
    members = load(release)["member_sha256"]
    rows = []
    for seed in SOURCE_SEEDS:
        case = credits / f"{seed}-parent"
        signed = by_seed[seed]
        resource = source_rows[seed]
        paths = {name: case / name for name in ("verified.json", "native-input.csv", "applied.csv", "controls.csv",
                                                "policy-trace.npz", "record-stage1.bin")}
        require(all(sha(path) == members[f"{case.name}/{name}"] for name, path in paths.items()),
                "Immutable original Normal TRAIN archive member changed")
        proof = load(paths["verified.json"])
        require(proof["seed"] == seed and proof["role"] == "train" and proof["passed"] and proof["native_rank"] == 1
                and proof["sha256"] == PARENT and not proof["stage2"], "Not the frozen parent Normal Game Start")
        native, control, applied = (table(paths[name]) for name in ("native-input.csv", "controls.csv", "applied.csv"))
        observed, slots = slot_words(case, native, "game_start")
        require(np.all(observed["stage"] == 1) and np.all(observed["shot"] == 0) and not np.any(observed["continues"]),
                "The original Native rank/shot/course changed")
        with np.load(paths["policy-trace.npz"], allow_pickle=False) as trace:
            states = camera_rows(native, control, applied, trace)
            camera = trace["native_tick"]
            action = trace["action"]
            require(np.array_equal(direction(control["requested"]), action[:, 0]), "Movement head does not match the sealed input")
            require(np.array_equal(control["requested"] & 1, action[:, 2]), "Shooting head does not match the sealed input")
            require(np.all(states["tick"] == camera), "The native control did not match its original camera clock")
            first_tick = int(camera[0])
        terminal = signed["terminal_native_tick"]
        ticks = np.arange(first_tick + 1, terminal + 1)
        require(all(tick in slots[1] for tick in ticks), "Missing independent native current/previous slot evidence")
        words = np.array([slots[1][tick] for tick in ticks])
        witness = signed["first_confirmed_witness"]
        entry = witness["native_tick"] if witness else None
        rows.append(dict(seed=seed, role="train", shot="Reimu A", policy_sha256=PARENT,
                         trace_sha256=sha(paths["policy-trace.npz"]), original_endpoint="game_over", stage2=False,
                         sampled_decisions=len(camera), requested_fire_decisions=int(action[:, 2].sum()),
                         requested_bomb_decisions=int(action[:, 3].sum()), original_letty_name_entry=entry,
                         native_spares_at_entry=witness["native_spares"] if witness else None,
                         native_bombs_at_entry=witness["native_bombs"] if witness else None,
                         original_bomb_spend_units=sum(event["amount"] for event in resource["bomb_spends"]),
                         counts=summarize_actions(ticks, words, entry)))
    return rows, sha(indexed), sha(source)


def rates(counts):
    return {key: counts[key] / counts["native_words"] for key in ("shooting", "focus", "movement", "no_fire")}


def aggregate(rows):
    names = sorted({name for row in rows for name in row["counts"]})
    result = {}
    for name in names:
        sources = [row["counts"][name] for row in rows
                   if name in row["counts"] and row["counts"][name]["native_words"]]
        if not sources:
            continue
        total = Counter()
        for counter in sources:
            total.update({k: v for k, v in counter.items() if k != "longest_no_fire_run"})
        result[name] = dict(credits=len(sources), actual_native_counts=dict(total), native_word_rate=rates(total),
                            direction_change_rate_per_adjacent_tick=total["direction_changes"]/total["adjacent_words"],
                            longest_same_credit_no_fire_run=max(row["longest_no_fire_run"] for row in sources))
    return result


def audit(humans, human_archives, common_release, credits, visual, output):
    human, template = bank_context(humans, human_archives, visual)
    normal, witness, resources = normal_credit_context(common_release, credits, visual)
    write(output, dict(role="train", difficulty="TH07 1.00b Normal Reimu A", authors=len(human),
                       human_index_sha256=HUMAN_INDEX, normal_parent_policy_sha256=PARENT,
                       native_normal_release_sha256=sha(common_release), original_name_reference_sha256=template,
                       original_normal_name_witness_sha256=witness, original_bomb_spend_source_sha256=resources,
                       original_normal_train_credits=len(normal), original_human_distinct_train_replays=len(human),
                       human_total_original_gray_camera_frames=sum(row["raw_camera_rows"] for row in human),
                       human_uncapped_causal_four_tick_windows=sum(row["replay_causal_four_tick_windows"] for row in human),
                       human_native_phase_counts=aggregate(human), policy_native_phase_counts=aggregate(normal),
                       human_rows=human, policy_rows=normal,
                       game_ending_evidence=("Native observer clocks and input slots are available. These archives do not log boss HP or timer "
                                             "phase at closure, so authored replay progression does not establish HP kills vs timer-out."),
                       interpretation=("Original sampled words are counted over playable native clock exposure. Bomb key ticks differ "
                                       "from the independently observed stock spends. The 384-tick aligned stratum starts at the "
                                       "first confirmed on-camera name witness and includes short original endings with their actual exposure. "
                                       "Late absolute strata are conditioned on survival and do not compare matched game state.")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("humans", "human_archives", "common_release", "credits", "visual", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(**vars(args))
