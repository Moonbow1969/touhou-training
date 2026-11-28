"""Seal a portable original Lingering Cold TRAIN phase and intake report."""

import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.score_th07_held_practice import load, save
from scripts.score_th07_letty_full_horizon import PHASE_ORDER
from scripts.th07_retail_fragment_intake import require, sha


def summarize(index, output):
    ledger = load(index)
    require(ledger["complete"] and not ledger.get("missing") and ledger["role"] == "train",
            "Wait until the registered original TRAIN ledger has every physical disposition")
    rows = []
    for issued in ledger["rows"]:
        row = {key: value for key, value in issued.items()
               if key not in ("raw_policy_trace", "boundary_hud_rgb", "technical_failure")}
        if "physical_audit" in issued:
            physical = index.parent / issued["physical_audit"]
            require(sha(physical) == issued["physical_audit_sha256"], "Independently verified original changed")
            proof = load(physical)
            require(proof["physical_endpoint_verified"] and proof["role"] == "train" and proof["seed"] == row["seed"],
                    "Expected complete and role-bound original phase source")
            row.update({k: proof[k] for k in ("actual_deaths", "native_bomb_units_spent", "end_stock",
                                             "first_loss_elapsed_ticks", "verified_playable_phase_witnesses")})
        elif "technical_failure" in issued:
            disposition = index.parent / f"{row['seed']}-source.json"
            row["unresolved_original_disposition_sha256"] = sha(disposition)
        for entry, digest in (("file", "sha256"), ("receipt", "receipt_sha256"),
                              ("duration_sidecar", "duration_sha256"), ("duration_receipt", "duration_receipt_sha256")):
            if entry in row:
                require(sha(index.parent / row[entry]) == row[digest], "Normalized TRAIN evidence changed")
        rows.append(row)
    known = [row for row in rows if "verified_playable_phase_witnesses" in row]
    admitted = [row for row in known if row["qualified"]]
    summary = dict(
        role="train", registration_sha256=ledger["registration_sha256"], intake_index_sha256=sha(index),
        original_capture_mode=ledger.get("original_capture_mode", ledger.get("gray_capture_mode", "playfield")),
        registered_originals=len(rows), verified_originals=len(known), strict_originals=len(admitted),
        outcomes=dict(Counter(r["outcome"] for r in known)),
        phase_prefix_counts={name: sum(name in r["independently_confirmed_phase_prefix"] for r in known)
                             for name in PHASE_ORDER[1:]},
        observed_phase_clear_captures={str(r["seed"]): r["observed_original_spell_counts"] for r in known},
        physical_decisions=sum(r["decisions"] for r in known),
        strict_decisions=sum(r["decisions"] for r in admitted),
        native_ticks=sum(r["native_ticks"] for r in known),
        source_native_bombs_used=sum(r["native_bomb_units_spent"] for r in known),
        source_deaths=sum(r["actual_deaths"] for r in known),
        duration_index_episodes=sum("duration_sidecar" in r for r in known),
        smdp_actor_pure_decisions=sum(r.get("smdp_pure_actor_windows", 0) for r in known),
        smdp_missing_native_slots=sum(r.get("smdp_missing_original_native_slots", 0) for r in known),
        rows=rows,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}), sha(output))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    summarize(args.index, args.output)
