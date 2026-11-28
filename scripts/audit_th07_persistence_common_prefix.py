"""Compare native movement at the same early Stage 1 clock for held originals and TRAIN experts."""

import argparse
from pathlib import Path

import numpy as np

from scripts.audit_th07_movement_dwell import dwell
from scripts.audit_th07_movement_fire import HUMAN_INDEX, word_stats
from scripts.score_th07_held_practice import load, save
from scripts.score_th07_stage1_movement_native import LOCOMOTION_ARMS, PARENT_LOCOMOTION_ARMS, PERSISTENCE_ARMS, outline_direction_scope
from scripts.th07_retail_bank import training_stages
from scripts.th07_retail_fragment_intake import require, sha, slot_words, table


FIRST, LAST = 16, 1999


def extract(word):
    return dict(native=word_stats(word), direction_runs=dwell(word))


def audit(study, experts, archives, output, *, protocol_sha256):
    require(sha(study / "protocol.json") == protocol_sha256, "Original common-prefix protocol changed")
    results = study / "independent-results.json"
    index = study / "independent-intake/index.json"
    scored = load(results)
    require(scored["index_sha256"] == sha(index) and load(index)["complete"] and scored["protocol_sha256"] == protocol_sha256,
            "Original comparison did not seal")
    arms = tuple(scored["arm_assigned_outcome_bounds"])
    require(arms in (PERSISTENCE_ARMS, LOCOMOTION_ARMS, PARENT_LOCOMOTION_ARMS), "Unknown movement comparison arms")
    groups = {arm: [] for arm in arms}
    skipped, raw = [], []
    for row in load(index)["rows"]:
        path = index.parent / row["file"]
        require(row["sha256"] == sha(path), "Verified original receipt differs")
        original = load(path)
        seed, arm = original["seed"], original["arm"]
        if not (original["physical_endpoint_verified"] and original.get("stage1_native_ticks", -1) >= LAST):
            skipped.append(dict(seed=seed, arm=arm, last_verified_stage1_tick=original.get("stage1_native_ticks")))
            continue
        folder = study / "raw" / f"{seed}-{arm}"
        transfer_path = folder / "source-transfer.json"
        require(sha(transfer_path) == original["source_transfer_sha256"], "Original mechanism source changed")
        csvfile = folder / "native-input.csv"
        require(sha(csvfile) == load(transfer_path)["member_sha256"][csvfile.name], "Original native input changed")
        _, words = slot_words(folder, table(csvfile), "game_start")
        require(all(t in words[1] for t in range(FIRST, LAST+1)), "Missing original slot within the common early route")
        entered = extract(np.array([words[1][t] for t in range(FIRST, LAST+1)]))
        groups[arm].append(entered)
        raw.append(dict(seed=seed, arm=arm, role="held", summary=outline_direction_scope([entered])))
    authors = []
    for human in training_stages(experts, archives, HUMAN_INDEX, stage_number=1, optimizer_cap=False):
        words = human.replay_words[FIRST-1:LAST]
        require(len(words) == LAST - FIRST + 1, "Human replay misses common native prefix")
        authors.append(extract(words))
    epochs = {arm: dict(complete_prefixes=len(group), **outline_direction_scope(group)) for arm, group in groups.items()}
    save(output, dict(protocol_sha256=protocol_sha256, study_result_sha256=sha(results), roles={
        "human_reference": "TRAIN", "original_policy_comparison": "held"}, intervals=dict(first_tick=FIRST,last_tick=LAST),
        by_arm=epochs, per_credit=raw, excluded_technical_or_early_end=skipped,
        reference_exact_author_count=len(authors), reference_index_sha256=HUMAN_INDEX,
        human_reference=outline_direction_scope(authors),
        scope="Descriptive requirement of complete common clock coverage. Native switch rates and dwell have no influence on primary outcomes."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "experts", "archives", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--protocol-sha256", required=True)
    audit(**vars(cli.parse_args()))
