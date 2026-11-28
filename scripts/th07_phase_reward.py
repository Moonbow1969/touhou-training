"""Place verified original same-phase boss damage on exact policy intervals."""

import json
import numpy as np

from scripts.th07_retail_fragment_intake import require, sha


PHASES = ("nonspell1_sub38", "normal_spell1_id3", "nonspell2_sub39", "normal_final_spell_id7")
COEFFICIENT = .25


def load_labels(manifest, registration):
    require(sha(manifest) == registration, "Physical damage-label registration changed")
    plan = json.loads(manifest.read_bytes())
    require(plan["role"] == "train" and plan["schema"] == "th07-native-phase-damage-v1",
            "Damage rewards only admit independently documented original TRAIN labels")
    rows = {}
    for item in plan["originals"]:
        path = (manifest.parent / item["receipt"]).resolve()
        require(path.is_relative_to(manifest.parent.resolve()) and sha(path) == item["sha256"],
                "A registered damage source changed after qualification")
        proof = json.loads(path.read_bytes())
        seed = item["seed"]
        require(seed not in rows and proof["seed"] == seed and proof["source_role"] == "train"
                and proof["source_transfer_sha256"] == item["source_transfer_sha256"]
                and proof["role"] == "train" and proof["row_qualification"] == "same-tick-input-stock-score-pose",
                "Damage source differs from the qualified original")
        rows[seed] = proof
    return rows


def native_damage_reward(ticks, durations, signed, gamma):
    """Apply only strictly positive, explicitly witnessed health changes."""
    cutoff = ticks + durations
    result = np.zeros(len(ticks))
    witnesses = {}
    for row in signed["events"]:
        when, phase, first = (row[key] for key in ("native_tick", "phase", "first_witnessed_tick"))
        before, after, cap = (row[key] for key in ("hp_before", "hp_after", "phase_entry_hp"))
        require(phase in PHASES and first < when and 0 <= after < before <= cap
                and when not in witnesses
                and row["same_boss_phase"] and row["two_qualified_native_ticks"],
                "An ambiguous boss transition was offered as damage")
        slot = np.searchsorted(cutoff, when, side="left")
        require(slot < len(ticks) and ticks[slot] < when <= cutoff[slot],
                "Authenticated boss damage falls outside the original actions")
        units = (before - after) / cap
        witnesses[when] = (phase, units)
        result[slot] += COEFFICIENT * units * gamma ** ((when - ticks[slot] - 1.) / 4.)
    totals = {phase: sum(u for p, u in witnesses.values() if p == phase) for phase in PHASES}
    require(all(0 <= units <= 1.000001 for units in totals.values()), "Duplicate native damage was credited")
    return result, dict(qualified_damage_ticks=len(witnesses), fraction_by_phase=totals,
                        undiscounted_normalized_reward=COEFFICIENT * sum(totals.values()))
