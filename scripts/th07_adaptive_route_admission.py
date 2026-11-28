"""Admit only literal first-stable clocks from the keyed TH07 adaptive roster."""

import hashlib
import json
import struct
import tarfile
from io import BytesIO

import numpy as np

from scripts.th07_retail_fragment_intake import PARENT, require, sha


ADAPTIVE_PLAN_SHA = "d3c6b363182c798d21804d5f40582795f1c34e84f354784276cafae8757fc6a2"
SELECTOR_SHA = "4762c72e276de9d0f9971097eb254d5b4746c885f2c68a0ee99b9900845099c6"
POLICY_SHA = "f4b7268495980b1733614f201068658dbe9e0cab9fcdd9463e71da2177c4dcd6"
VERIFIER_SHA = "5cfeaec275440fcf7b24aeb2c0481dc789daedbcb80c1f623ef7a891ecf73a98"
OUTCOME_AMENDMENT_SHA = "911c6232df32c904f9515550f44490adefb740631b2a364f2c618eb62e1a2835"
OUTCOME_VERIFIER_SHA = "e9e37653d8ba94806f677062cd4853d98646ea508944d4a02d15907c84c5aacb"
OUTCOME_VALIDATOR_SHA = "3867e674d5dc2156c4e4c66b845a4dbbc11e6c7ebea8c281bbbe7c478cebf11a"
OUTCOME_REGRESSION_SHA = "8983d28b495e4e3ff7b57b3b9fb416e1dfa4a6198c86db9dde090fd80f862d91"
ENDEAVOR_REGISTRATIONS = {
    21772162: "de96175639fef104b19a13ad2b4e54bba14da2dddc7bf04ced6bcfe6c98d167b",
    21772164: "839a7d1f0d5fd562a5faa203a7805fa16d34ac963d71b9951f728f319d681388",
    21772166: "d028c0184cbae1f5ea67b40abf13e61969fa713cea70215885979c80170a4aa8",
}
ENDEAVOR_ORDER_SHA = "a4798d4a1dcb7d85af2c781896aba48d1445604c0cce862c4bb7519f9e31b2ea"
EARLY_DUPLICATE_SHA = "17bce12eb125be50dcee44a8497ce85392bde3f6fc2b0eeaf6c42526c578a0cc"
ENDEAVOR_164_VERIFIER_SHA = "3c7ace11be604bb461ea8423410781cc1240c4f4ad5af7ea403cc58aa94a98a6"
ENDEAVOR_164_VALIDATOR_SHA = "fba52bf5cb67e6177ff42dc45ccc1f5cf869ab9b69becad42432ffbf06c4f34b"
ENDEAVOR_164_REGRESSION_SHA = "8e47d613618611d6810c8c639a1e5db21a483c935da9aee2d37dde4c42c67aa1"
ENDEAVOR_164_STRICT_SHA = "b5fc32e03c4774089a1a2b081f0cf1ee1aa392d28452cef1c117c8d39fe02d7e"
ENDEAVOR_SCHEDULING_SHA = "d0d9344aeab8f7618a0112356c411c758564239a6af43984d277e951e08cdd12"
ENDEAVOR_166_VERIFIER_SHA = "52543ff049c48fa73198cf3f476f459ea814cc35b5edbe9b2a2053656e8a865e"
ENDEAVOR_166_STRICT_SHA = "3c5e9d22c88997ce4987982ab53d6eff6539f787869a555731cc3d800d6b93fe"
SCHEDULING_WITNESS_SHA = "e02e21d140526e9f410fb4418c2e9efb84a8dcfb2b0952cb3f876244a5e2ec69"
SCHEDULING_CHECKER_SHA = "5d110b66be4a1b3642c2ea4f790156572cfd03aad67769bfadef11399d6460cf"
ENDEAVOR_SOURCE_AUTHORITY = {
    21772162: dict(verifier=OUTCOME_VERIFIER_SHA, validator=OUTCOME_VALIDATOR_SHA,
                   regression=OUTCOME_REGRESSION_SHA),
    21772164: dict(verifier=ENDEAVOR_164_VERIFIER_SHA, validator=ENDEAVOR_164_VALIDATOR_SHA,
                   regression=ENDEAVOR_164_REGRESSION_SHA, order=ENDEAVOR_ORDER_SHA,
                   strict=ENDEAVOR_164_STRICT_SHA),
    21772166: dict(verifier=ENDEAVOR_166_VERIFIER_SHA, validator=ENDEAVOR_164_VALIDATOR_SHA,
                   regression=ENDEAVOR_164_REGRESSION_SHA, order=ENDEAVOR_SCHEDULING_SHA,
                   strict=ENDEAVOR_166_STRICT_SHA),
}
REGISTRATIONS = {
    21772161: "e87a239e67504ea48b7b50c7f3330ea4fd11a10ad4739f153ab9d244b8f46e43",
    21772163: "f1803e9ce0ef97d82c2ee25f7ae1441a88d2b7da30054939e4074e8b29ab2cd4",
    21772165: "04487a2b46451ad053ffc2cc3571c17b8f9c9304e8ede3a30509959870aeb66e",
    21772167: "8ab7f561d52979eaec4e5b5484bb407848f39576f27b248b01c06497776b1cfb",
}
FIELDS = ("tick", "stageclock", "word", "previous", "slot_event", "lives", "bombs", "misses",
          "power", "state", "respawn_countdown", "border", "bomb_active", "supervisor",
          "boss_present", "active", "spell_index", "boss_sub", "lifetime_callback",
          "timer_callback_tick", "timer_callback_sub", "x_bits", "y_bits")
PHASE_WIRE = struct.Struct("<" + "i" * len(FIELDS))
WIRE_BYTES = 46272
COLOR_START = 13824
COLOR_END = 46080


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_member(archive, name):
    candidates = [item for item in archive.getmembers() if item.name.removeprefix("./") == name]
    require(len(candidates) == 1 and candidates[0].isfile(), f"Missing or ambiguous physical member {name}")
    with archive.extractfile(candidates[0]) as stream:
        return stream.read()


def add_adaptive_roster(roster, path, initial_sha, endeavor_amendment=None, endeavor_order=None,
                        endeavor_scheduling=None):
    require(sha(path) == ADAPTIVE_PLAN_SHA, "Adaptive source roster is not the prospectively keyed document")
    document = json.loads(path.read_bytes())
    require(document["initial_cohort_plan_sha256"] == initial_sha and document["parent_sha256"] == PARENT,
            "Adaptive plan fact does not bind the initial cohort and parent")
    ids = [row["credit_id"] for row in document["sources"]]
    prior = {row["credit_id"] for row in roster["anchors"]}
    require(len(ids) == len(set(ids)) and not prior.intersection(ids), "Adaptive credit overlaps another source")
    registered = [dict(row, adaptive_scientific_plan_sha256=ADAPTIVE_PLAN_SHA)
                  for row in document["sources"] if row["credit_id"] in REGISTRATIONS]
    require(len(registered) == len(REGISTRATIONS), "Keyed adaptive row missing from the prospective roster")
    if endeavor_amendment is not None:
        require(sha(endeavor_amendment) == OUTCOME_AMENDMENT_SHA, "Unknown Endeavor evidence amendment")
        amendment = json.loads(endeavor_amendment.read_bytes())
        require(amendment["initial_adaptive_plan_sha256"] == ADAPTIVE_PLAN_SHA, "Endeavor amended another adaptive roster")
        allowed = {21772162}
        if endeavor_order is not None:
            require(sha(endeavor_order) == ENDEAVOR_ORDER_SHA, "Unknown Endeavor duplicate-first amendment")
            order = json.loads(endeavor_order.read_bytes())
            require(order["seed"] == order["controller_seed"] == 21772164
                    and order["parent_outcome_sha256"] == OUTCOME_AMENDMENT_SHA
                    and order["prior_adaptive_plan_sha256"] == ADAPTIVE_PLAN_SHA
                    and order["early_duplicate_sha256"] == EARLY_DUPLICATE_SHA
                    and order["regression_sha256"] == ENDEAVOR_164_REGRESSION_SHA
                    and order["fixed_only_prior_to_outcomes"] is True, "Endeavor duplicate-first authority differs")
            allowed.add(21772164)
        if endeavor_scheduling is not None:
            require(sha(endeavor_scheduling) == ENDEAVOR_SCHEDULING_SHA, "Unknown Endeavor scheduling amendment")
            scheduling = json.loads(endeavor_scheduling.read_bytes())
            require(scheduling["credit_id"] == 21772166
                    and scheduling["parent_adaptive_plan_sha256"] == ADAPTIVE_PLAN_SHA
                    and scheduling["outcome_evidence_amendment_sha256"] == OUTCOME_AMENDMENT_SHA,
                    "Endeavor scheduling amendment binds a different original or verification contract")
            allowed.add(21772166)
        extra = [dict(row, adaptive_scientific_plan_sha256=ADAPTIVE_PLAN_SHA, outcome_amendment_sha256=OUTCOME_AMENDMENT_SHA)
                 for row in document["sources"] if row["credit_id"] in allowed
                 and row["credit_id"] in amendment["future_credit_ids"] and row["host"] == "endeavor"]
        require(len(extra) == len(allowed), "Keyed Endeavor row missing from the amended roster")
        for row in extra:
            authority = ENDEAVOR_SOURCE_AUTHORITY[row["credit_id"]]
            if "order" in authority:
                row["order_amendment_sha256"] = authority["order"]
        registered.extend(extra)
    roster["anchors"].extend(registered)


def window_binding(registration, enrolled, registration_sha):
    """Validate the nominal source nomination before reading treatment results."""
    low, high = enrolled["anchor_window"]
    code = registration["policy_code_sha256"]
    endeavor = enrolled.get("outcome_amendment_sha256") == OUTCOME_AMENDMENT_SHA
    keys = ENDEAVOR_REGISTRATIONS if endeavor else REGISTRATIONS
    authority = ENDEAVOR_SOURCE_AUTHORITY[enrolled["credit_id"]] if endeavor else {}
    require(registration_sha == keys.get(registration["seed"])
            and registration["adaptive_scientific_plan_sha256"] == ADAPTIVE_PLAN_SHA
            and registration["credit_id"] == registration["seed"] == registration["controller_seed"]
            and registration["host"].lower() == enrolled["host"]
            and registration["selection_method"] == "first-known-native-stable-in-predeclared-band"
            and registration["tick"] == low == registration["nominal_band_lower"]
            and registration["nominal_band_upper"] == high
            and registration["anchor_ticks"] == registration["prospective_band"] == [low, high]
            and code["policy.py"] == POLICY_SHA and code["phase_clock.py"] == registration["selector_sha256"] == SELECTOR_SHA
            and registration["portable_verifier_sha256"] == authority.get("verifier", VERIFIER_SHA)
            and 4 <= low <= high and low % 4 == high % 4 == 0,
            "Adaptive original registration, host, selector or nominal band differs")
    if endeavor:
        require(registration["outcome_amendment_sha256"] == OUTCOME_AMENDMENT_SHA
                and registration["outcome_validator_sha256"] == authority["validator"]
                and registration["tested_regression_sha256"] == authority["regression"],
                "Endeavor verifier, amendment or original evidence regression changed")
    if "order" in authority:
        require(registration["order_amendment_sha256"] == enrolled["order_amendment_sha256"] == authority["order"]
                and registration["early_duplicate_qualifier_sha256"] == EARLY_DUPLICATE_SHA
                and registration["branch_order"][:2] == ["s0-free", "s0-fixed-tape"],
                "Endeavor early duplicate went outside its registered ordering")
    if authority.get("order") == ENDEAVOR_SCHEDULING_SHA:
        require(registration["observed_scheduling_sha256"] == SCHEDULING_WITNESS_SHA
                and registration["scheduling_checker_sha256"] == SCHEDULING_CHECKER_SHA
                and registration["resource_guard"]["isolated_cpus"] == [9, 15]
                and registration["resource_guard"]["io_cpu"] == 3 and registration["resource_guard"]["inference_cpu"] == 7,
                "Endeavor protected vCPU scheduling does not match the observed enrollment")
    return low, high


def rejected(row):
    """Independently mirror the registered selector's fixed native predicate."""
    pair = row["phase_pair"]
    require(len(pair) == 2, "Malformed original state pair")
    before, current = pair
    for expected, item in zip((row["tick"] - 1, row["tick"]), pair, strict=True):
        if (item["tick"], item["stageclock"]) != (expected, expected) or expected <= 0:
            return "native tick gap"
        if any(item[k] for k in ("state", "border", "bomb_active")):
            return "pivot has an active player state, border, bomb or prior miss"
    if current["previous"] != before["word"] or current["word"] != row["word"]:
        return "source/restore action slot seam"
    stock = ("lives", "bombs", "power", "misses", "respawn_countdown")
    if any(current[key] != before[key] for key in stock) or (current["lives"], current["bombs"]) != (row["spares"], row["bombs"]):
        return "unverified current/previous stock or original HUD"
    if not 0 <= current["power"] <= 128 or min(current["lives"], current["bombs"]) < 0:
        return "out-of-range original inventory"
    if row["gui_pointer"] <= 0 or row["message"] >= 0 or row["message"] == -2 or any(item["slot_event"] & 6 for item in pair):
        return "dialogue or contact seam"
    return None


def camera_witness(row, packet):
    pair = list(dict(zip(FIELDS, values, strict=True)) for values in PHASE_WIRE.iter_unpack(packet[COLOR_END + 8:]))
    require(digest(packet[:COLOR_START]) == row["camera_sha256"]
            and digest(packet[COLOR_START:COLOR_END]) == row["rgb_sha256"]
            and struct.unpack_from("<Ii", packet, COLOR_END) == (row["gui_pointer"], row["message"])
            and pair == row["phase_pair"], f"Camera and two original-state cells differ at tick {row['tick']}")


def candidate_receipt(row):
    reason = rejected(row)
    return dict(tick=row["tick"], gray_hud_sha256=row["camera_sha256"], rgb_sha256=row["rgb_sha256"],
                gui_pointer=row["gui_pointer"], message=row["message"], spares=row["spares"], bombs=row["bombs"],
                native_pair=row["phase_pair"], disposition="ineligible" if reason else "selected",
                reason=reason or "first verified predicate success inside prospective band")


def verify_candidate_prefix(archive, band, pivot):
    source = read_member(archive, "prefix/decisions.ndjson")
    history = read_member(archive, "prefix/cameras.bin")
    pre = [json.loads(line) for line in source.splitlines()]
    cameras = [row for row in pre if "camera_sha256" in row]
    require(bool(pre) and len(history) == len(cameras) * WIRE_BYTES, "Original camera journal is incomplete")
    expected, actual_tick = [], None
    for index, row in enumerate(cameras):
        camera_witness(row, history[index * WIRE_BYTES:(index + 1) * WIRE_BYTES])
        if row["kind"] == 1 and band[0] <= row["tick"] <= band[1]:
            decision = candidate_receipt(row)
            expected.append(decision)
            if decision["disposition"] == "selected":
                actual_tick = row["tick"]
                break
    names = {m.name.removeprefix("./") for m in archive.getmembers()}
    log_raw = (read_member(archive, "prefix/candidate-eligibility.ndjson")
               if "prefix/candidate-eligibility.ndjson" in names else b"")
    require([json.loads(line) for line in log_raw.splitlines()] == expected, "Adaptive candidate order or evidence was rewritten")
    if pivot is not None:
        require(pre[-1] == pivot and actual_tick == pivot["tick"] and len(cameras) == len(pre)
                and [row["tick"] for row in pre] == list(range(4, actual_tick + 1, 4))
                and all(row["kind"] == 1 for row in pre)
                and [item["tick"] for item in expected] == list(range(band[0], actual_tick + 1, 4)),
                "Literal pivot is not the first fully witnessed native boundary")
    else:
        require(actual_tick is None and "pivot.json" not in names, "A signed no-anchor result concealed an eligible pivot")
    return pre, dict(anchor_selection="first-stable-in-window", anchor_window=list(band),
                     candidate_count=len(expected), candidate_log_sha256=digest(log_raw),
                     original_prefix_sha256=digest(source), original_prefix_camera_sha256=digest(history))


def proved_inherited_words(archive, prefix, pivot, arm):
    """Read all prior original consumed words from each physical continuation's inherited journal."""
    with tarfile.open(fileobj=BytesIO(read_member(archive, f"{arm}/raw.tgz"))) as native:
        buffer = read_member(native, "practice-record-prefix.bin")
    require(len(buffer) >= 44 and (len(buffer) - 44) % 4 == 0, "Malformed retail recording prefix")
    records = np.frombuffer(buffer[44:], dtype="<u2").reshape(-1, 2)
    tick = pivot["tick"]
    require(len(records) > tick, "Retail recording does not reach its claimed anchor")
    for row in prefix[:-1]:
        at = row["tick"]
        require("applied_mask" in row and np.all(records[at + 1:at + 5, 0] == row["applied_mask"]),
                f"Verified original prefix word mismatch at tick {at}")
    slots = records[tick-3:tick+1]
    require([tuple(map(int, column)) for column in slots[-2:]] ==
            [(v["word"], v["slot_event"]) for v in pivot["phase_pair"]],
            "Original recorded key/event pairs differ from the selected control interval")
    return digest(records[:tick+1].tobytes())
