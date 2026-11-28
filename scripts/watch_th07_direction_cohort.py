"""Verify a fixed original TRAIN roster and refresh the offline grouped diagnostic."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from runpy import run_path
import time
from zipfile import ZipFile

import numpy as np
import torch

from scripts.score_th07_direction_snapshot import ARMS, decisions
from scripts.th07_retail_fragment_intake import OBSERVER, PARENT, require, sha
from scripts.train_th07_direction_safety import HORIZON, SCHEMA, load, run, verify_binding


MIN_MIXED = 3
ARMS_WITH_REFERENCE = (*ARMS, "natural", "source")
BINDINGS = dict(protocol_sha256="protocol.json", result_sha256="independent-result.json",
                prior_gray_sha256="prior-gray.bin", prefix_sha256="prefix/decisions.ndjson",
                reference_sha256="source-evidence.tar.gz")
DEPLOYMENT_IN_ARM_PROTOCOL = ("direction_probe.py", "run_direction_probe.sh", "resume_reference_branches.sh")


def write(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    pending.replace(path)


def dispositions(path):
    if not path.is_file():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines()
    if raw and not raw.endswith(b"\n"):
        lines.pop()
    return [json.loads(line) for line in lines]


def original_binding(study, output, seed):
    return dict(study=Path(os.path.relpath(study, output)).as_posix(), source_group=seed,
                **{key: sha(study / name) for key, name in BINDINGS.items()})


def release_members(study, ledger, registration_sha, cap, members):
    seed = ledger["seed"]
    name = f"th07-original-direction-train-{seed}.zip"
    require(ledger["archive"] == name, "Original release asset name is outside the registered credit")
    path = study / name
    require(path.stat().st_size <= cap and sha(path) == ledger["archive_sha256"], "Original release archive size or SHA changed")
    with ZipFile(path) as source:
        info = source.infolist()
        require(len(info) == len({m.filename for m in info}) and sum(m.file_size for m in info) <= cap,
                "Duplicate or over-budget original release ZIP contents")
        with source.open("roster-registration.json") as evidence:
            require(hashlib.file_digest(evidence, "sha256").hexdigest() == registration_sha,
                    "Released original belongs to a different prospective roster")
        for name in members:
            with source.open(name) as evidence:
                require(hashlib.file_digest(evidence, "sha256").hexdigest() == sha(study / name),
                        f"Released original member changed: {name}")
    return path.stat().st_size


def no_anchor(study, ledger, registration_sha, cap):
    archive_size = release_members(study, ledger, registration_sha, cap, ("protocol.json", "prefix-evidence.tar.gz"))
    require(not (study / "selected.json").exists() and ledger["fully_verified_directions"] == 0 and not ledger["mixed"],
            "No-anchor disposition disagrees with the original snapshot ledger")
    rows = decisions(study / "prefix/decisions.ndjson")
    require(rows[-1]["kind"] in (2, 4, 5) and rows[-1]["tick"] > 0, "No-anchor original did not reach a documented endpoint")
    proof = run_path(str(OBSERVER / "record_proof.py"))["verify_archive"](study / "prefix/native")
    return dict(seed=ledger["seed"], disposition="no-anchor", admitted=False, mixed=False,
                archived_bytes=archive_size, endpoint_tick=rows[-1]["tick"], native_journal_sha256=proof["journal_sha256"])


def restored_snapshot(study, plan, result, limits):
    anchor = result["original_anchor"]
    stage_rng = int(anchor["stage_rng"])
    require(0 <= stage_rng <= 0xffff and int(anchor["tick"]) >= plan["minimum_native_tick"] and
            [int(anchor[k]) for k in ("spares", "bombs", "power", "native_misses", "bomb_active")] == [0, 0, 128, 0, 0],
            "Frozen original stock, first-miss state or stage RNG is outside the registered start")
    state_path = study / "presample-rng.bin"
    random = torch.Generator(device="cpu").set_state(torch.from_numpy(np.fromfile(state_path, dtype=np.uint8)))
    require(random.initial_seed() == plan["seed"], "Stored pre-sample CPU RNG does not belong to the registered original seed")
    elapsed = {}
    for name, action in [("save.jsonl", "save"), *((f"{arm}-restore.jsonl", "restore") for arm in (*ARMS, "natural"))]:
        receipt = decisions(study / name)
        timing, qmp = receipt
        require(timing["operation"] == action and 0 <= timing["overlay_bytes"] <= limits["vm_overlay_bytes"] and
                timing["ms"] >= 0 and qmp["status"]["status"] == "paused" and qmp["status"]["running"] is False,
                f"Original save/restore receipt is outside the registered envelope: {name}")
        elapsed[name] = timing["ms"]
    return dict(snapshot_original_stage_rng=stage_rng, sampler_seed=random.initial_seed(),
                sampler_state_sha256=sha(state_path), snapshot_timing_ms=elapsed)


def intake(study, enrollment, ledger, roster, registration_sha, output, menu_repair, followup):
    seed = enrollment["seed"]
    plan = load(study / "protocol.json")
    limits = roster["resource_budget"]
    cap = limits["per_case_bytes"]
    approved_deploy = roster["implementation_sha256"]["deploy_direction_probe.py"]
    if menu_repair and menu_repair["seed"] == seed and plan.get("menu_staging_resumed"):
        approved_deploy = menu_repair["deploy_sha256"]
    if followup and seed in followup["untouched_seeds"]:
        approved_deploy = followup["deployment_source_sha256"]
    require(plan["seed"] == seed and plan["role"] == "train" and plan["parent_sha256"] == PARENT and
            plan["reference_miss_lookback"] == enrollment["lookback"] and plan["minimum_native_tick"] == 128 and
            plan["horizon_native_ticks"] == roster["primary_label_native_ticks"] == HORIZON and
            plan["followup_ticks"] == roster["followup_native_ticks"] == 160 and plan["restore_before_reference"] is True and
            plan["max_local_bytes"] == cap and plan["max_vm_overlay_bytes"] == limits["vm_overlay_bytes"] and
            plan["deployment_source_sha256"] == approved_deploy and
            all(plan["sources_sha256"][name] == roster["implementation_sha256"][name] for name in DEPLOYMENT_IN_ARM_PROTOCOL),
            "Executed original protocol differs from the frozen roster or approved menu-only repair")
    if ledger["status"] == "no-anchor":
        return no_anchor(study, ledger, registration_sha, cap), None

    frozen = original_binding(study, output, seed)
    require(frozen["result_sha256"] == ledger["score_sha256"] and ledger["fully_verified_directions"] == 9,
            "Independent nine-direction score did not match the sealed physical disposition")
    receipts = ("save.jsonl", *(f"{arm}-restore.jsonl" for arm in (*ARMS, "natural")))
    members = ("protocol.json", "independent-result.json", "selected.json", "selected-original.csv", "reference-pivot.json",
               "prior-gray.bin", "presample-rng.bin", "prefix/decisions.ndjson", "prefix/original-gray-hud.bin",
               *receipts, *(f"{arm}-evidence.tar.gz" for arm in ARMS_WITH_REFERENCE))
    archive_size = release_members(study, ledger, registration_sha, cap, members)
    result = load(study / "independent-result.json")
    restore = restored_snapshot(study, plan, result, limits)
    data = verify_binding(frozen, output)
    labels = data["miss"]
    mixed = bool(labels.any() and not labels.all())
    require(mixed == ledger["mixed"] and data["group"] == seed, "Original did not reproduce its signed independent mixed disposition")
    misses_160 = sum(x["first_native_miss_relative_tick"] is not None for x in data["followup"])
    native_ticks = sum(result["arms"][arm]["observed_native_ticks"] for arm in ARMS) + result["natural"]["observed_native_ticks"]
    receipt = dict(seed=seed, disposition="sealed", admitted=True, mixed=mixed, h64_misses=int(labels.sum()),
                   h160_misses=misses_160, directions=9, pivot=data["tick"], lookback=enrollment["lookback"],
                   camera_sha256=data["camera"], protocol_sha256=frozen["protocol_sha256"], score_sha256=frozen["result_sha256"],
                   release_sha256=ledger["archive_sha256"], archived_bytes=archive_size,
                   audited_post_intervention_native_ticks=native_ticks, **restore)
    return receipt, frozen


def summarize(checked, enrollment, status, latest):
    admitted = [row for row in checked if row["admitted"]]
    return dict(status=status, enrolled=len(enrollment), physically_disposed=len(checked), sealed=len(admitted),
                mixed=sum(row["mixed"] for row in admitted), no_anchor=sum(row["disposition"] == "no-anchor" for row in checked),
                exact_pass_fraction=len(admitted) / len(checked) if checked else None,
                mixed_among_exact_fraction=sum(row["mixed"] for row in admitted) / len(admitted) if admitted else None,
                h64_misses=sum(row["h64_misses"] for row in admitted), h160_misses=sum(row["h160_misses"] for row in admitted),
                prospective_direction_labels=9 * len(admitted), archived_bytes=sum(row.get("archived_bytes", 0) for row in checked),
                save_and_restore_wall_ms=sum(sum(row["snapshot_timing_ms"].values()) for row in admitted),
                audited_post_intervention_native_ticks=sum(row["audited_post_intervention_native_ticks"] for row in admitted),
                receipts=checked, latest_diagnostic=latest)


def ordered_technical_closure(path, expected_sha, registration, registration_sha, roster, seeds, followup_sha, followup):
    require(sha(path) == expected_sha, "Technical closure authorization bytes changed")
    closure = load(path)
    seed = closure["seed"]
    require(followup and seed == seeds[-2] and closure["next_seed"] == seeds[-1] and
            closure["registration_sha256"] == registration_sha and closure["status"] == "closed-with-exclusions" and
            closure["original_fit_sources"] == closure["original_fit_rows"] == 0 and
            closure["stop_and_exclude"] is True and closure["re_enroll_607"] is False and
            closure["unchanged_deploy_sha256"] == followup["deployment_source_sha256"] and
            closure["previously_signed_menu_amendment_sha256"] == followup_sha,
            "Closure does not authorize only the still-unused next original in this roster")
    ledger = registration.with_name("dispositions.jsonl")
    prefix_rows = seeds.index(seed) + 1
    raw_prefix = b"".join(ledger.read_bytes().splitlines(keepends=True)[:prefix_rows])
    require(raw_prefix.endswith(b"\n") and hashlib.sha256(raw_prefix).hexdigest() == closure["prior_dispositions_sha256"],
            "Previously recorded original dispositions changed before the technical closure")
    named = f"th07-original-direction-technical-{seed}.zip"
    asset = registration.parents[1] / f"th07-direction-rolling-{seed}" / named
    cap = roster["resource_budget"]["per_case_bytes"]
    release = f"th07-direction-{seed % 1000}-technical-{closure['next_seed'] % 1000}-continuation"
    require(closure["evidence_archive"] == named and sha(asset) == closure["evidence_sha256"] and asset.stat().st_size <= cap and
            closure["remote_release_url"] ==
                f"https://github.com/Moonbow1969/touhou-training/releases/tag/{release}",
            "Technical archive bytes or released asset do not match the fixed closure")
    return closure


def watch(args):
    registration, baseline, output = args.registration.resolve(), args.baseline.resolve(), args.output.resolve()
    require(sha(registration) == args.registration_sha256 and sha(baseline) == args.baseline_sha256 and sha(args.parent) == PARENT,
            "Frozen roster, prior TRAIN cohort or parent digest changed")
    roster = load(registration)
    enrollment = roster["independent_train_source_roster"]
    seeds = [row["seed"] for row in enrollment]
    require(roster["role"] == "train" and roster["title"] == 7 and roster["directions_per_state"] == 9 and
            roster["max_one_actual_source_per_seed"] is True and seeds == list(dict.fromkeys(seeds)) and
            len(seeds) == roster["max_original_starts"], "Invalid fixed original-training roster")
    repair = args.menu_repair
    if repair:
        require(sha(repair) == args.menu_repair_sha256, "Pre-game menu-only repair receipt changed")
        repair = load(repair)
        require(repair["original_roster_sha256"] == args.registration_sha256 and repair["seed"] == seeds[0],
                "Menu-only repair covers a different original")
    followup = args.followup_menu_repair
    if followup:
        require(sha(followup) == args.followup_menu_repair_sha256, "Untouched-start deployment amendment changed")
        followup = load(followup)
        require(repair and followup["role"] == "train" and followup["original_roster_sha256"] == args.registration_sha256 and
                followup["first_menu_repair_sha256"] == args.menu_repair_sha256 and followup["untouched_seeds"] == seeds[1:] and
                followup["original_game_dispatched_for_these_seeds"] is False and
                followup["deployment_source_sha256"] == repair["deploy_sha256"],
                "Follow-up repair does not preserve the already-approved menu-only implementation")
    closure = None
    if args.technical_closure:
        require(args.continuation and sha(args.continuation) == args.continuation_sha256,
                "Technical closure requires the exact signed next-start authorization")
        closure = ordered_technical_closure(args.technical_closure, args.technical_closure_sha256, registration,
                                           args.registration_sha256, roster, seeds, args.followup_menu_repair_sha256, followup)
        continuation = load(args.continuation)
        require(continuation["original_roster_sha256"] == args.registration_sha256 and
                continuation["original_dispositions_before_launch_sha256"] == closure["prior_dispositions_sha256"] and
                continuation["technical_closure_sha256"] == args.technical_closure_sha256 and
                continuation["unstarted_seed"] == closure["next_seed"] and continuation["unchanged_acceptance"] is True and
                continuation["no_reenrollments"] is True and continuation["physical_host"] == roster["host"] and
                continuation["already_signed_menu_amendment_sha256"] == args.followup_menu_repair_sha256 and
                continuation["required_prior_deploy_sha256"] == closure["unchanged_deploy_sha256"],
                "Next-start authorization does not preserve the original roster and technical exclusion")
    output.mkdir(parents=True, exist_ok=True)
    prior = load(baseline)
    parent_rows = []
    mixed = 0
    require(prior["schema"] == SCHEMA and prior["role"] == "train" and [r["source_group"] for r in prior["rows"]] == [21769533, 21769535],
            "Unknown source entered the frozen baseline diagnostic")
    for row in prior["rows"]:
        source = verify_binding(row, baseline.parent)
        mixed += int(source["miss"].any() and not source["miss"].all())
        study = (baseline.parent / row["study"]).resolve()
        parent_rows.append({**row, "study": Path(os.path.relpath(study, output)).as_posix()})
    checked, seen, latest = [], [], None
    status_path = output / "progress.json"
    until = time.monotonic() + args.timeout_seconds
    while True:
        rows = dispositions(registration.with_name("dispositions.jsonl"))
        require(rows[:len(seen)] == seen and [row["seed"] for row in rows] == seeds[:len(rows)],
                "Prospective original disposition was modified or came from outside the roster order")
        for ledger, assignment in zip(rows[len(seen):], enrollment[len(seen):]):
            seed = assignment["seed"]
            if ledger["status"] not in ("sealed", "no-anchor"):
                receipt = dict(seed=seed, disposition=ledger["status"], admitted=False, mixed=False)
                if not closure or any(ledger[k] != closure[k] for k in ("seed", "status", "original_fit_sources")):
                    checked.append(receipt)
                    write(status_path, summarize(checked, enrollment, "technical-stop", latest))
                    return
                receipt.update(technical_closure_sha256=args.technical_closure_sha256,
                               continuation_sha256=args.continuation_sha256,
                               technical_release_sha256=closure["evidence_sha256"], next_seed=closure["next_seed"])
                checked.append(receipt)
                seen.append(ledger)
                write(output / f"{seed}.json", receipt)
                print(json.dumps(receipt, sort_keys=True), flush=True)
                continue
            try:
                study = registration.parents[1] / f"th07-direction-rolling-{seed}"
                receipt, frozen = intake(study, assignment, ledger, roster, args.registration_sha256, output, repair, followup)
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                checked.append(dict(seed=seed, disposition="verification-error", admitted=False, mixed=False, error=str(error)))
                write(status_path, summarize(checked, enrollment, "technical-stop", latest))
                raise
            checked.append(receipt)
            seen.append(ledger)
            sealed_receipt = output / f"{seed}.json"
            if sealed_receipt.is_file():
                require(load(sealed_receipt) == receipt, "Previously admitted original receipt changed")
            else:
                write(sealed_receipt, receipt)
            print(json.dumps(receipt, sort_keys=True), flush=True)
            if frozen:
                parent_rows.append(frozen)
                mixed += int(receipt["mixed"])
                if mixed >= MIN_MIXED:
                    cohort = output / f"cohort-through-{seed}.json"
                    report = output / f"fit-through-{seed}.json"
                    enrollment_proof = dict(schema=SCHEMA, role="train", parent_sha256=PARENT, horizon_native_ticks=HORIZON,
                                            minimum_mixed_source_groups=MIN_MIXED, compare_direction_prior=True,
                                            roster_sha256=args.registration_sha256, base_cohort_sha256=args.baseline_sha256,
                                            rows=parent_rows)
                    if closure and seed == closure["next_seed"]:
                        enrollment_proof.update(excluded_original=closure["seed"],
                                                technical_closure_sha256=args.technical_closure_sha256,
                                                continuation_sha256=args.continuation_sha256)
                    if cohort.is_file():
                        require(load(cohort) == enrollment_proof, "Frozen development cohort changed after intake")
                    else:
                        write(cohort, enrollment_proof)
                    if report.is_file():
                        require(load(report)["manifest_sha256"] == sha(cohort), "Existing diagnostic belongs to another cohort")
                    else:
                        run(cohort, sha(cohort), args.parent, report)
                    latest = dict(through_seed=seed, manifest_sha256=sha(cohort), report_sha256=sha(report), name=report.name)
            write(status_path, summarize(checked, enrollment, "watching", latest))
        status = "complete" if len(seen) == len(enrollment) else "watching"
        if status == "watching" and time.monotonic() >= until:
            status = "bounded-watch-ended"
        write(status_path, summarize(checked, enrollment, status, latest))
        if status != "watching" or args.once:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--registration", required=True, type=Path)
    cli.add_argument("--registration-sha256", required=True)
    cli.add_argument("--baseline", required=True, type=Path)
    cli.add_argument("--baseline-sha256", required=True)
    cli.add_argument("--parent", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--menu-repair", type=Path)
    cli.add_argument("--menu-repair-sha256")
    cli.add_argument("--followup-menu-repair", type=Path)
    cli.add_argument("--followup-menu-repair-sha256")
    cli.add_argument("--technical-closure", type=Path)
    cli.add_argument("--technical-closure-sha256")
    cli.add_argument("--continuation", type=Path)
    cli.add_argument("--continuation-sha256")
    cli.add_argument("--poll-seconds", type=float, default=10)
    cli.add_argument("--timeout-seconds", type=float, default=7200)
    cli.add_argument("--once", action="store_true")
    watch(cli.parse_args())
