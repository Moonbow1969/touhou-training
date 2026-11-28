"""Audit a registered TH07 retail whole-credit cadence screen."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from scripts.audit_th07_movement_fire import RELATIVE_TICKS, word_stats
from scripts.audit_th07_normal_letty_reach import features, match, related
from scripts.score_th07_stage1_movement_native import lifetime, physical
from scripts.th07_retail_bank import direction
from scripts.th07_retail_fragment_intake import require, sha, slot_words, table


ARMS = ("m4", "m8", "m16")
BOSS_TEMPLATE = "b23523da052fc164cf30602b74c503d66be50d19f958b463f23a2b63a185d091"


def load(path):
    return json.loads(path.read_bytes())


def native_movement(words, first, last):
    ticks = np.asarray(sorted(t for t in words if first <= t <= last))
    if not len(ticks):
        return None
    keys = np.asarray([words[int(t)] for t in ticks])
    segments = np.split(direction(keys), np.flatnonzero(np.diff(ticks) != 1) + 1)
    moving_runs, neutral_runs = [], []
    changes, adjacent = 0, 0
    for segment in segments:
        switches = np.flatnonzero(np.diff(segment)) + 1
        changes += len(switches)
        adjacent += len(segment) - 1
        for run in np.split(segment, switches):
            (neutral_runs if run[0] == 4 else moving_runs).append(len(run))
    stats = word_stats(keys)
    stats.update(direction_changes=changes, adjacent_words=adjacent,
                 neutral_dwell_q10_q50_q90=np.quantile(neutral_runs, [.1, .5, .9]).tolist() if neutral_runs else None,
                 moving_dwell_q10_q50_q90=np.quantile(moving_runs, [.1, .5, .9]).tolist() if moving_runs else None)
    return stats


def audit(folder, enrollment, protocol, templates):
    proof_path = folder / "source-transfer.json"
    disposition_path = folder / "disposition.json"
    if not (proof_path.is_file() and disposition_path.is_file()):
        return dict(enrollment, status="awaiting-disposition", eligible=False)
    proof = load(proof_path)
    require(proof["protocol_sha256"] == protocol and proof["host"] == enrollment["host"]
            and proof["seed"] == enrollment["seed"] and proof["arm"] == enrollment["arm"],
            "Transferred cadence evidence differs from registration")
    for name, digest in proof["member_sha256"].items():
        require(sha(folder / name) == digest, f"Transferred original changed: {name}")
    disposition = load(disposition_path)
    require(all(disposition[k] == v for k, v in enrollment.items()), "Cadence enrollment differs from disposition")
    result = dict(enrollment, status=disposition["status"], eligible=False, disposition_sha256=sha(disposition_path))
    if disposition["status"] not in ("verified", "control-not-qualified", "ending-awaiting-original-verification"):
        return result

    native = table(folder / "native-input.csv")
    ctl, ack = table(folder / "controls.csv"), table(folder / "applied.csv")
    live, words = slot_words(folder, native, "ordinary")
    stage_ids = np.unique(live["stage"])
    received = np.searchsorted(native["ns"], ctl["camera_ns"], side="right") - 1
    require(np.all(received >= 0), "Missing stage around a cadence decision")
    states = native[received]
    result.update(physical(folder, enrollment, native, live, stage_ids, words))
    timing = lifetime(native, live, states)
    result["stage1_playable_native_ticks"] = timing["stage1_playable_native_ticks"]
    result["stage1_deaths"] = timing["stage1_deaths"]
    result["native_bomb_units_spent"] = timing["native_bomb_units_spent"]

    with np.load(folder / "policy-trace.npz", allow_pickle=False) as trace:
        ticks, frames = trace["native_tick"], trace["frames"]
        sampled, applied = trace["sampled_action"], trace["action"]
    require(len(ticks) == len(sampled) == len(applied) == len(ack) == len(ctl), "Native decisions or samples missing")
    require(np.array_equal(ctl["tick"], ticks) and np.array_equal(ack["camera_tick"], ticks)
            and np.array_equal(ack["applied_tick"], ticks) and np.array_equal(ack["requested_word"], ctl["requested"]),
            "Native acknowledged cadence receipts differ")
    expected = sampled.copy()
    buckets = (ticks - 4) // enrollment["move_hold_ticks"]
    starts = np.flatnonzero(np.r_[True, np.diff(buckets) != 0])
    expected[:, 0] = np.repeat(sampled[starts, 0], np.diff(np.r_[starts, len(ticks)]))
    require(np.array_equal(expected, applied), "Intervention changed something other than the enrolled Move cadence")
    m = applied[:, 0]
    masks = np.asarray([16, 0, 32])[m // 3] | np.asarray([64, 0, 128])[m % 3]
    masks |= 4 * applied[:, 1] | applied[:, 2] | 2 * applied[:, 3]
    require(np.array_equal(masks, ctl["requested"]), "Cadence policy trace does not encode the physical requested keys")
    response = (ack["apply_ns"] - ctl["camera_ns"]) / 1e6
    require(np.all(response >= 0), "Native action acknowledgment predates the camera")
    result.update(cadence_verified=True, decision_rows=len(ticks), sampled_move_updates=len(starts),
                  held_move_different_from_sample=int((sampled[:, 0] != applied[:, 0]).sum()),
                  response_p95_ms=float(np.quantile(response, .95)), response_max_ms=float(response.max()))
    if (folder / "verified.json").is_file():
        receipt = load(folder / "verified.json")
        require(sha(folder / "verified.json") == disposition["verified_sha256"], "Signed game audit differs")
        result["eligible"] = bool(receipt["passed"] and not receipt["skipped_decisions"]
                                  and receipt["strict_exact"] == receipt["complete_windows"]
                                  and not receipt["stale"] and response.max() <= 100)
        result["native_window_proof"] = {k: receipt[k] for k in
                                         ("skipped_decisions", "strict_exact", "complete_windows", "max_synchronous_observer_ms")}

    take = np.flatnonzero(states["stage"] == 1)
    scores = match(features(frames[take]), templates)
    matches = related(scores, ticks[take])
    result["verified_letty_entry"] = None
    result["after_letty_movement"] = None
    if len(matches):
        j = int(matches[0])
        entry = states[take[j]]
        start = int(ticks[take[j]])
        result["verified_letty_entry"] = dict(tick=start, spares=int(entry["lives"]), bombs=int(entry["bombs"]),
                                               scores=scores[j:j + 3].tolist())
        result["after_letty_movement"] = native_movement(words[1], start + 1, start + RELATIVE_TICKS)
    result["stage1_movement"] = native_movement(words[1], 5, timing["stage1_native_ticks"])
    return result


def rates(blocks, bootstrap):
    if not blocks:
        return None
    counts = np.asarray([[[arms[a]["stage1_deaths"], arms[a]["stage1_playable_native_ticks"]]
                          for a in ARMS] for arms in blocks])
    def ratio(total):
        return (total[..., 1:, 0] / total[..., 1:, 1]) / (total[..., :1, 0] / total[..., :1, 1])

    point = ratio(counts.sum(axis=0))
    draws = ratio(counts[bootstrap].sum(axis=1))
    p_values = []
    for index in (1, 2):
        two = counts[:, [0, index]]
        swaps = np.asarray(list(product((0, 1), repeat=len(blocks))))
        x = two[np.arange(len(blocks))[None, :], swaps].sum(axis=1)
        y = two[np.arange(len(blocks))[None, :], 1 - swaps].sum(axis=1)
        permuted = y[:, 0] * x[:, 1] / (y[:, 1] * x[:, 0])
        p_values.append(float(np.mean(permuted <= point[index - 1] + 1e-12)))
    low, high = np.argsort(p_values)
    adjusted = [0.0, 0.0]
    adjusted[low] = min(1.0, 2 * p_values[low])
    adjusted[high] = max(p_values[high], adjusted[low])
    return {a: dict(death_rate_ratio=float(point[j]), bootstrap_95=np.quantile(draws[:, j], [.025, .975]).tolist(),
                    paired_one_sided_p=p_values[j], holm_p=adjusted[j])
            for j, a in enumerate(ARMS[1:])}


def summary(rows):
    return {arm: dict(complete=len(group), stage2=sum(r["stage2_reached"] for r in group), endings=sum(r["ending"] for r in group),
                      letty_verified=sum(bool(r["verified_letty_entry"]) for r in group),
                      native_bombs=sum(r["native_bomb_units_spent"] for r in group),
                      deaths=sum(r["stage1_deaths"] for r in group),
                      playable_ticks=sum(r["stage1_playable_native_ticks"] for r in group),
                      terminal_spares=[r["terminal_stock"][0] for r in group], terminal_bombs=[r["terminal_stock"][1] for r in group])
            for arm in ARMS if (group := [r for r in rows if r["arm"] == arm and r.get("physical_endpoint_verified")])}


def main(study, template, output):
    protocol = study / "protocol.json"
    require(sha(template) == BOSS_TEMPLATE, "Frozen original Letty reference changed")
    with np.load(template, allow_pickle=False) as refs:
        templates = [refs["name"], refs["tail"]]
    plan = load(protocol)
    digest = sha(protocol)
    cases = [audit(study / "raw" / f"{r['seed']}-{r['arm']}", r, digest, templates) for r in plan["lanes"]]
    strict = {}
    for r in cases:
        if r["eligible"]:
            strict.setdefault(r["seed"], {})[r["arm"]] = r
    by_host = {}
    blocks = []
    for seed, block in strict.items():
        if set(block) == set(ARMS):
            by_host.setdefault(block["m4"]["host"], []).append(len(blocks))
            blocks.append(block)
    rng = np.random.default_rng(21772219)
    boot = np.concatenate([rng.choice(i, size=(100_000, len(i))) for i in by_host.values()], axis=1) if blocks else None
    strict_summary = summary([r for block in blocks for r in block.values()])
    comparison = rates(blocks, boot)
    progress = [r for r in cases if r["status"] == "awaiting-disposition"]
    result = dict(protocol_sha256=digest, cases=cases, all_verified_physical=summary(cases),
                  strict_triplets=[block["m4"]["seed"] for block in blocks], strict_summary=strict_summary,
                  strict_comparisons=comparison, pending=len(progress), selection_eligible=not progress and len(blocks) >= 6)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "template", "output"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
