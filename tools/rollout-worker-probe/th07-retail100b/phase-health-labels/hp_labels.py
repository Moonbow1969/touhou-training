"""Export positive same-phase HP changes with native input, pose, stock and score proof.

Run with Python under normal assertions. Both arguments refer to an already archived
official original, first the twice-sampled playback, then the original controller.
No model or game process is required. All omitted comparisons remain unknown.
"""
import argparse
import csv
import hashlib
import io
import json
import struct
import tarfile
from collections import Counter
from pathlib import Path
from phase_signature import phase_signature

PHASES = ("nonspell1_sub38","normal_spell1_id3","nonspell2_sub39","normal_final_spell_id7")
A6 = "a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def stable(capture, fields):
    grouped = {}
    for r in capture:
        t = int(r["tick"])
        values = tuple(float(r[k]) for k in fields)
        if t not in grouped:
            grouped[t] = values
        elif grouped[t] != values:
            grouped[t] = None
    return grouped

def csv_rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def adjacent_qualified(prev, cur, require_bonus_clock=False):
    """Returns a reason when the observed enemy/health interval is ambiguous."""
    if int(cur["tick"]) != int(prev["tick"])+1:
        return "nonadjacent"
    for key in ("boss_pointer","max_hp","active","lifetime_callback","timer_callback_tick","timer_callback_sub"):
        if cur[key] != prev[key]:
            return "owner_health_scale_or_callback_changed"
    if int(cur["boss_pointer"]) <= 0:
        return "absent_boss"
    timer, prior = int(cur["boss_elapsed"]), int(prev["boss_elapsed"])
    bound = int(cur["timer_callback_tick"])
    if timer != prior+1 or prior < 0 or bound <= 0 or timer >= bound:
        return "timer_frozen_reset_or_deadline"
    if cur["active"] == "1":
        bonus_delta = int(cur["spell_timer"])-int(prev["spell_timer"])
        lost_bonus = prev["capture_eligible"] == cur["capture_eligible"] == "0"
        if bonus_delta != 1 and (require_bonus_clock or bonus_delta != 0 or not lost_bonus):
            return "bonus_timer_transition_or_unexplained_change"
    return None

def join_phase_hp(capture, original, require_bonus_clock=False):
    """Return a TRAIN receipt plus full classified interval counts for one original."""
    capture, original = Path(capture), Path(original)
    reg = read(capture/"registration.json")
    custody = read(capture/"source-custody.json")
    assert reg["source_role"] == "train" and reg["source_actor_sha256"] == A6
    assert sha(capture/"registration.json") == custody["registration_sha256"]
    assert sha(capture/"phase-source.tar.gz") == custody["sha256"]
    for name, digest in reg["original_sha256"].items():
        assert sha(original/name) == digest, name
    for name, digest in reg["source_sidecar"].items():
        assert sha(original/"contact-observer"/name) == digest, name
    transfer = read(original/"source-transfer.json")
    for name in ("native-input.csv","record-stage1.bin","policy-trace.npz","official-policy.rpy"):
        assert transfer["member_sha256"][name] == reg["original_sha256"][name]
    with tarfile.open(capture/"phase-source.tar.gz","r:gz") as f:
        raw = {m.name:f.extractfile(m).read() for m in f if m.isfile()}
    assert {k:hashlib.sha256(v).hexdigest() for k,v in raw.items()} == custody["members"]
    assert int(raw["replay/reader.exit"]) == 0
    rows = list(csv.DictReader(io.StringIO(raw["replay/phase.csv"].decode())))
    physical = {int(r["tick"]):r for r in rows}
    assert len(rows)==len(physical) and list(physical)==sorted(physical)
    native = csv_rows(original/"native-input.csv")
    pose = stable(csv_rows(original/"contact-observer/original-contact.csv"),["x","y","state","respawn_countdown","lives","bombs","misses"])
    valid_native = [r for r in native if (r["stage"],r["rank"],r["shot"],r["continues"],r["retry"])==("1","1","0","0","0") and r["tick"]==r["stageclock"]]
    stocks = stable(valid_native,["score","lives","bombs","misses","bombs_used"])
    keys = stable(valid_native,["word","previous_word"])
    record = list(struct.iter_unpack("<HH",(original/"record-stage1.bin").read_bytes()[44:]))
    counters, reasons, first, events, totals = Counter(),Counter(),{},[],Counter()
    labels, intervals = {},Counter()
    for t, r in physical.items():
        ok = 2<=t<=len(record) and (int(r["word"]),int(r["previous"]),int(r["slot_event"])) == (record[t-1][0],record[t-2][0],record[t-1][1])
        ok = ok and keys.get(t-1)==(int(r["word"]),int(r["previous"])) and stocks.get(t)==tuple(float(r[k]) for k in ("score","lives","bombs","misses","spent"))
        ok = ok and pose.get(t)==tuple(float(r[k]) for k in ("player_x","player_y","state","countdown","lives","bombs","misses"))
        counters["original_matched_ticks"] += bool(ok)
        tag=phase_signature(r) if ok else "unknown"
        labels[t]=tag
        if tag not in PHASES or labels.get(t-1) != tag:
            if phase_signature(r) in PHASES:
                reasons["missing_adjacent_known_phase_or_original_match"] += 1
            continue
        previous=physical[t-1]
        hp, old_hp, upper=int(r["hp"]),int(previous["hp"]),int(r["max_hp"])
        reason=adjacent_qualified(previous,r,require_bonus_clock)
        if reason:
            reasons[reason]+=1
            continue
        if not 0 < old_hp <= upper or not 0 < hp <= upper:
            reasons["zero_or_invalid_hp_endpoint"] += 1
            continue
        entry=first.setdefault(tag,{"native_tick":t-1,"hp":old_hp,"boss_pointer":int(r["boss_pointer"])})
        bound=int(r["lifetime_callback"])
        if int(r["boss_pointer"]) != entry["boss_pointer"] or old_hp > entry["hp"] or hp > entry["hp"] or (bound>0 and min(hp,old_hp)<=bound):
            reasons["entry_or_life_callback_boundary"]+=1
            continue
        intervals[tag]+=1
        if hp==old_hp:
            continue
        if hp>old_hp:
            reasons["hp_increase"]+=1
            continue
        totals[tag]+=old_hp-hp
        events.append(dict(native_tick=t,phase=tag,first_witnessed_tick=entry["native_tick"],hp_before=old_hp,hp_after=hp,phase_entry_hp=entry["hp"],same_boss_phase=True,two_qualified_native_ticks=True))
    assert len({e["native_tick"] for e in events})==len(events)
    assert all(total <= first[phase]["hp"] for phase,total in totals.items())
    return dict(role="train",source_role="train",seed=reg["source_id"],source_transfer_sha256=reg["original_sha256"]["source-transfer.json"],row_qualification="same-tick-input-stock-score-pose",events=events,source_policy=A6,phase_intervals=dict(intervals),entry=first,native_hp_removed=dict(totals),excluded_interval_reasons=dict(reasons),strict_original_match_rows=counters["original_matched_ticks"],raw_phase_ticks=len(rows),last_tick=max(physical),bonus_clock_sensitivity=bool(require_bonus_clock),archive_sha256=custody["sha256"],registration_sha256=custody["registration_sha256"])
if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("capture","original","out"):
        parser.add_argument(n,type=Path)
    a=parser.parse_args()
    result=join_phase_hp(a.capture,a.original)
    tmp=a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    tmp.replace(a.out)
    print(result["seed"],len(result["events"]),result["native_hp_removed"],result["phase_intervals"])

