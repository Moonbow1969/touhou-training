"""Aggregate one-pass original replay camera diagnostics by frozen TRAIN author."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.score_th07_paired_camera import digest, load, write_report
from scripts.score_th07_paired_replay_fixture import BANK, score
from scripts.th07_retail_fragment_intake import require, sha


SECOND_BANK = "cc8a2b41603bc7a60544ea69bd494b0ad72ef9b3f26d4e71708cf6f66b008b32"


def run(args):
    registration = args.wave / "registration.json"
    require(sha(registration) == args.wave_sha256, "Frozen no-reroll author cohort changed")
    plan = load(registration)
    require(plan["role"] == "engineering" and plan["human_source_role"] == "train" and len(plan["frozen_arms"]) == 7 and
            sha(args.green / "independent.json") == plan["predecessor_sha256"] and
            sha(args.green / "registration.json") == args.green_registration_sha256, "First author or TRAIN-only wave changed")
    green = load(args.green / "registration.json")
    roster = {1: dict(id=1, author=green["author"], host=green["host"], replay_sha256=green["replay_sha256"],
                      registration_sha256=args.green_registration_sha256, before_role_sha256=green["prior_audit_sha256"])}
    roster.update({row["id"]: row for row in plan["frozen_arms"]})
    require(len(roster) == 8 and len({r["author"].casefold() for r in roster.values()}) == 8, "Repeated registered original author")
    progress_bytes = (args.wave / "eight-author-proof.json").read_bytes()
    require(digest(progress_bytes) == args.acquisition_proof_sha256, "Frozen physical acquisition ledger changed")
    progress = json.loads(progress_bytes)
    attempts = {r["id"]: r for r in progress["single_pass_attempts"]}
    require(len(attempts) == len(progress["single_pass_attempts"]) and set(attempts) <= set(roster) and
            progress["registered_authors"] == 8 and
            (not progress["finished"] or not progress["outstanding"]), "Unexpected physical replay disposition")

    rows, missing = [], []
    for seed, entry in sorted(roster.items()):
        record = attempts.get(seed, {})
        if not record.get("full_audit_sha256") or not record.get("physical_archive_sha256"):
            missing.append(dict(author=entry["author"], source_id=seed, disposition=record.get("status", "no_sealed_original_receipt")))
            continue
        directory = args.green if seed == 1 else args.wave / "raw" / str(seed)
        actual = load(directory / "registration.json")
        require(record["author"] == actual["author"] == entry["author"] and actual["host"].casefold() == entry["host"].casefold() and
                record["source_sha256"] == actual["replay_sha256"] == entry["replay_sha256"] and
                actual["prior_audit_sha256"] == entry["before_role_sha256"], "Physical replay does not belong to the expected original")
        bank_study, bank_source = args.base_bank if seed < 11 else args.second_bank
        result = score(SimpleNamespace(study=directory, parent=args.parent,
                                       archive_name="original-th07-greeny-replay-paired-camera.tar.gz" if seed == 1 else
                                                    f"original-th07-replay-shadow-author-{seed:02d}.tar.gz",
                                       registration_sha256=entry["registration_sha256"], result_sha256=record["full_audit_sha256"],
                                       archive_sha256=record["physical_archive_sha256"], bank_study=bank_study, bank_source=bank_source,
                                       bank_index_sha256=BANK if seed < 11 else SECOND_BANK))
        require(result["source_id"] == seed and result["author"] == entry["author"], "Original author slot changed")
        rows.append(result)
    ok = [r for r in rows if r["heads"] is not None]
    macro = {}
    for head in ("movement", "focus"):
        if ok:
            old, new, argmax = [float(np.mean([r["heads"][head][k] for r in ok]))
                                for k in ("ordinary_nll", "fenced_nll", "argmax_disagreement")]
            macro[head] = dict(ordinary_nll=old, fenced_nll=new, relative_nll_decrease_percent=100*(old-new)/old, argmax_disagreement=argmax)
    wins = sum(r["heads"]["movement"]["relative_nll_decrease_percent"] >= 2 for r in ok)
    report = dict(role="engineering", source_role="train", wave_registration_sha256=args.wave_sha256,
                  acquisition_progress_sha256=digest(progress_bytes), original_authors_registered=8,
                  exact_original_author_receipts=len(rows), evaluable_authors=len(ok),
                  paired_targets=sum(r["paired_contexts"] for r in rows), author_cases=rows, missing=missing,
                  macro=macro, physical_roster_closed=progress["finished"], at_least_two_percent_movement_wins=wins,
                  replay_diagnostic_status="pass" if progress["finished"] and wins >= 6 else
                                           "below_threshold" if progress["finished"] and len(ok) >= 6 else
                                           "insufficient_pairs" if progress["finished"] else "still_collecting",
                  fit_performed=False, optimizer_rows=0, ordinary_gate_rows=0)
    write_report(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "author_cases"}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("wave", "green", "parent", "output"):
        cli.add_argument(name, type=Path)
    for name in ("wave", "green-registration", "acquisition-proof"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--base-bank", nargs=2, type=Path, required=True, metavar=("STUDY", "SOURCE"))
    cli.add_argument("--second-bank", nargs=2, type=Path, required=True, metavar=("STUDY", "SOURCE"))
    run(cli.parse_args())
