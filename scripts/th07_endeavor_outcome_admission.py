"""Keep the signed Endeavor outcome sensitivity separate from complete native state."""

import json
import tarfile
from io import BytesIO

import numpy as np

from scripts.th07_adaptive_route_admission import (
    ADAPTIVE_PLAN_SHA, EARLY_DUPLICATE_SHA, ENDEAVOR_SOURCE_AUTHORITY, ENDEAVOR_SCHEDULING_SHA,
    OUTCOME_AMENDMENT_SHA, POLICY_SHA, SCHEDULING_CHECKER_SHA, SCHEDULING_WITNESS_SHA,
    SELECTOR_SHA, digest, read_member,
)
from scripts.th07_retail_fragment_intake import PARENT, require, sha


def receipt_custody(path, archive, registration, checked, central, archive_digest):
    """Authenticate both separately sealed verifier results for the same raw original."""
    strict_path = path / "strict-native-check.json"
    strict = json.loads(strict_path.read_bytes())
    identity = registration["seed"]
    authority = json.loads(read_member(archive, "execution-binding.json"))
    enrollment = sha(path / "registration.json")
    require(digest(read_member(archive, "registration.json")) == enrollment
            and authority["seed"] == strict["seed"] == checked["seed"] == identity
            and authority["registration_sha256"] == strict["registration_sha256"] == checked["registration_sha256"] == enrollment
            and authority["adaptive_registration_sha256"] == ADAPTIVE_PLAN_SHA
            and authority["outcome_amendment_sha256"] == central["outcome_amendment_sha256"] == checked["outcome_amendment_sha256"] == OUTCOME_AMENDMENT_SHA
            and authority["parent_sha256"] == PARENT and authority["strict_prefix"] is True
            and authority["files"]["verify_adaptive.py"] == checked["outcome_verifier_sha256"] == registration["portable_verifier_sha256"]
            and authority["files"]["outcome_check.py"] == checked["outcome_validator_sha256"] == registration["outcome_validator_sha256"]
            and authority["files"]["policy.py"] == POLICY_SHA and authority["files"]["phase_clock.py"] == SELECTOR_SHA
            and checked["case_sha256"] == archive_digest == central["case_sha256"]
            and checked["strict_native_check_sha256"] == central["strict_native_check_sha256"] == sha(strict_path)
            and central["independent_native_sha256"] == sha(path / "physical-native-check.json")
            and checked["outcome_exact"] is central["outcome_exact"]
            and checked["state_complete"] is central["state_complete"]
            and strict["qualified"] is central["strict_native_qualified"],
            "Endeavor original, amended outcome verifier, or independent strict state receipt differs")
    require(not checked["state_complete"] or (checked["outcome_exact"] and strict["qualified"]),
            "A complete-state source lacks the unchanged strict gate")
    expected=ENDEAVOR_SOURCE_AUTHORITY[identity]
    if "order" in expected:
        require(authority["files"]["early_duplicate.py"]==EARLY_DUPLICATE_SHA
                and checked["strict_verifier_sha256"]==expected["strict"],
                "Early duplicate qualifier or strict Endeavor verifier changed")
    if expected.get("order")==ENDEAVOR_SCHEDULING_SHA:
        witness=path/"per-thread-qualification.json"
        proof=json.loads(witness.read_bytes())
        threads=proof["final_thread_bindings"]
        vcpus={row["vcpu_index"]:row["effective_mask"] for row in threads if row["vcpu_index"] is not None}
        non_vcpus=[row["effective_mask"] for row in threads if row["vcpu_index"] is None]
        observed=proof["controlled_guest_activity"]
        require(sha(witness)==registration["observed_scheduling_sha256"]==SCHEDULING_WITNESS_SHA
                and authority["files"]["thread_pin.py"]==proof["source_sha256"]==SCHEDULING_CHECKER_SHA
                and proof["scope_only"] is True and vcpus=={0:[9],1:[15]}
                and non_vcpus and all(mask==[3] for mask in non_vcpus)
                and [row["guest_task_affinity"] for row in observed]==[0,1]
                and all(row["original_game_process_count"]==0 and row["verified_stopped_then_resumed"] for row in observed),
                "Endeavor scheduling replay lacks the exact owned vCPU and I/O witness")
    return strict


def gap_custody(raw, name, tick, branch):
    end = branch["observed_end_tick"]
    contact = branch["first_contact_tick"]
    with tarfile.open(fileobj=BytesIO(read_member(raw, f"{name}/raw.tgz"))) as original:
        state = np.frombuffer(read_member(original, "phase-native.bin"), dtype="<i4").reshape(-1, 25)
        words = np.frombuffer(read_member(original, "practice-record-prefix.bin")[44:], dtype="<u2").reshape(-1, 2)
    require(tick < end < len(state) and len(words) == end+1,
            "Outcome-only observed endpoint is outside the native journals")
    segment = np.arange(tick, end+1)
    regular = (state[segment, 23] == 1) & (state[segment, 24] == 0)
    missing = segment[~regular].tolist()
    require(missing == branch["unknown_pose_ticks"] and missing == [row["tick"] for row in branch["passive_gaps"]]
            and len(missing) <= 1 and (not missing or name not in ("s0-free", "s0-fixed-tape"))
            and branch["state_complete"] is (not missing), "Amended observer completeness changed")
    for entry in branch["passive_gaps"]:
        at = entry["tick"]
        low, high = state[at-1], state[at+1]
        real_contacts = segment[1:][(words[tick+1:, 1] & 2) != 0]
        require(entry["pose"] is entry["instantaneous_state"] is None
                and at > tick+16 and at % 4 not in (0, 3) and end-at > 16
                and np.all(np.abs(real_contacts-at) > 16)
                and np.all(state[at, 23:25] == 0) and np.array_equal(low[[5, 6, 7, 8]], high[[5, 6, 7, 8]])
                and not low[[9, 11, 12]].any() and not high[[9, 11, 12]].any()
                and entry["original_word"] == words[at, 0] and entry["original_event"] == words[at, 1] == 0
                and entry["previous_word_confirmed_by_next_live_row"] is True
                and high[3] == words[at, 0] and (contact is None or abs(contact-at)>16),
                "Outcome-only missing state crossed a protected tick or acquired an invented pose")
    return missing


def sensitivity_evidence(raw, checked, central, tick):
    """Revalidate declared unknown ticks from the same captured bytes without filling them."""
    branch_rows = checked["branches"]
    require(checked["outcome_exact"] and checked["qualified"] and checked["exact_native_gate"]
            and central["qualified"] and central["all_physical_controls_qualified"]
            and len(branch_rows) == 21 and not checked["issues"], "Complete outcome-only comparison is unavailable")
    require(set(branch_rows) == set(central["branch_receipts"]), "Endeavor independent branch membership differs")
    gaps = {}
    for name, branch in branch_rows.items():
        primary = central["branch_receipts"][name]
        require(branch["outcome_exact"] is primary["outcome_exact"] is True
                and branch["state_complete"] is primary["state_complete"]
                and branch["unknown_pose_ticks"] == primary["unknown_pose_ticks"]
                and branch["passive_gaps"] == primary["passive_gaps"],
                "Endeavor independent branches disagree about a physical gap")
        missing = gap_custody(raw, name, tick, branch)
        if missing:
            gaps[name] = missing
    require(sum(map(len, gaps.values())) == checked["passive_gap_count"] <= 2
            and checked["state_complete"] is (not gaps), "Endeavor observed state gap budget changed")
    return dict(state_complete=checked["state_complete"], outcome_exact=True,
                strict_native_check_sha256=checked["strict_native_check_sha256"],
                state_evidence="strict" if not gaps else "outcome-only-sensitivity",
                unknown_pose_ticks_by_arm=gaps)


def prospective_pair(raw, registration, checked):
    """Confirm the exact first physical pair and archive its pre-treatment gate."""
    names={item.name.removeprefix("./") for item in raw.getmembers()}
    if "early-duplicate-check.json" not in names:
        require(not checked["outcome_exact"],"Complete E164 result lacks its prospective duplicate check")
        return {"early_duplicate_executed":False}
    receipt=read_member(raw,"early-duplicate-check.json")
    gate=json.loads(receipt)
    arms=read_member(raw,"physical-arms").decode().splitlines()
    require(arms==registration["branch_order"][:len(arms)] and len(arms)>=2,
            "Physical Endeavor arms did not run in their registered order")
    if gate["passed"]:
        a,b=[checked["branches"][name] for name in arms[:2]]
        require(a["state_complete"] and b["state_complete"]
                and gate["source_tick"]==checked["anchor_tick"]
                and gate["end_tick"]==a["observed_end_tick"]==b["observed_end_tick"]
                and gate["contact_tick"]==a["first_contact_tick"]==b["first_contact_tick"]
                and gate["natural_actions"]==a["actions"]==b["actions"]
                and gate["native_states_exact"]==gate["end_tick"]-gate["source_tick"]+1
                and gate["original_words_events_exact"]==gate["end_tick"]+1
                and checked["duplicate"]["identical_numerical_native_trajectory"]
                and (not checked["outcome_exact"] or arms==registration["branch_order"]),
                "Endeavor early pair's authenticated state or endpoint differs")
    else:
        require(not checked["outcome_exact"] and arms==registration["branch_order"][:2],
                "Additional physical branches followed a failed early pair")
    return dict(early_duplicate_executed=True,early_duplicate_passed=gate["passed"],
                early_duplicate_sha256=digest(receipt),physical_arms_recorded_in_order=len(arms))
