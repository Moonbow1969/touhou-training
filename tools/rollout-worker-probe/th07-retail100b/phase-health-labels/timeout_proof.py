"""Prove a first-nonspell timer expiry from consecutive native samples and authentic source inputs."""
import argparse
import csv
import io
import struct
import tarfile
from pathlib import Path
from hp_labels import csv_rows, read, sha, stable

def inspect(capture, original):
    hp = read(capture/"hp-events.json")
    assert hp["archive_sha256"] == sha(capture/"phase-source.tar.gz")
    assert hp["source_transfer_sha256"] == sha(original/"source-transfer.json")
    reg=read(capture/"registration.json")
    for name in ("native-input.csv","record-stage1.bin"):
        assert sha(original/name)==reg["original_sha256"][name]
    assert sha(original/"contact-observer/original-contact.csv")==reg["source_sidecar"]["original-contact.csv"]
    native = [r for r in csv_rows(original/"native-input.csv") if (r["stage"],r["stageclock"],r["rank"],r["shot"],r["continues"],r["retry"])==("1",r["tick"],"1","0","0","0")]
    stocks=stable(native,["score","lives","bombs","misses","bombs_used"])
    keys=stable(native,["word","previous_word"])
    pose=stable(csv_rows(original/"contact-observer/original-contact.csv"),["x","y","state","respawn_countdown","lives","bombs","misses"])
    record=list(struct.iter_unpack("<HH",(original/"record-stage1.bin").read_bytes()[44:]))
    with tarfile.open(capture/"phase-source.tar.gz") as z:
        rows={int(r["tick"]):r for r in csv.DictReader(io.TextIOWrapper(z.extractfile("replay/phase.csv")))}
    fields=("tick","boss_pointer","boss_sub","hp","max_hp","active","spell_index","boss_elapsed","lifetime_callback","timer_callback_tick","timer_callback_sub","lives","bombs","misses","spent","score","word","previous")
    def matched(r):
        t=int(r["tick"])
        consumed=(int(r["word"]),int(r["previous"]))
        return t>=2 and t<=len(record) and consumed==keys.get(t-1) and (consumed[0],int(r["slot_event"]))==record[t-1] and consumed[1]==record[t-2][0] and stocks.get(t)==tuple(float(r[k]) for k in ("score","lives","bombs","misses","spent")) and pose.get(t)==tuple(float(r[k]) for k in ("player_x","player_y","state","countdown","lives","bombs","misses"))
    first=next((t for t,r in rows.items() if r["active"]=="1" and r["spell_index"]=="3" and r["boss_present"]=="1"),None)
    witness=None
    life_witness=None
    life_partial=None
    if first is not None and all(t in rows for t in range(first-3,first+2)):
        a,b,c,d,e=[rows[t] for t in range(first-3,first+2)]
        window=[a,b,c,d,e]
        complete=all(matched(r) for r in window) and len({r["boss_pointer"] for r in window})==1
        came_due=all(r["timer_callback_tick"]=="2400" and r["timer_callback_sub"]=="42" and r["lifetime_callback"]=="1700" and int(r["hp"])>1700 and r["active"]=="0" for r in [a,b]) and [int(a["boss_elapsed"]),int(b["boss_elapsed"])]==[2399,2400]
        transition=c["boss_elapsed"]=="0" and c["boss_sub"]=="42" and c["hp"]=="1700" and all(r["active"]=="1" and r["spell_index"]=="3" and r["boss_sub"]=="42" and r["timer_callback_tick"]=="3000" and r["hp"]=="1700" for r in [d,e])
        if complete and came_due and transition:
            assert int(c["tick"]) not in {r["native_tick"] for r in hp["events"]}
            witness=dict(source_word_state_stock_pose_checks=5,reset_native_tick=int(c["tick"]),before_hp=int(b["hp"]),after_hp=int(c["hp"]),excluded_reset_hp=int(b["hp"])-int(c["hp"]),rows=[{k:int(r[k]) for k in fields} for r in window])
        crossed_life=all(r["timer_callback_tick"]=="2400" and r["timer_callback_sub"]=="42" and r["lifetime_callback"]=="1700" and r["active"]=="0" for r in [a,b]) and int(a["hp"])>1700 and 0<int(b["hp"])<=1700 and 0<int(a["boss_elapsed"])+1==int(b["boss_elapsed"])<2400
        if complete and crossed_life and transition:
            assert int(c["tick"]) not in {r["native_tick"] for r in hp["events"]}
            life_witness=dict(source_word_state_stock_pose_checks=5,reset_native_tick=int(c["tick"]),before_hp=int(b["hp"]),after_hp=int(c["hp"]),attack_age_before_reset=int(b["boss_elapsed"]),rows=[{k:int(r[k]) for k in fields} for r in window])
        if crossed_life and transition and not complete:
            life_partial=dict(strict_five_sample_witness=False,source_matches=[dict(native_tick=int(r["tick"]),exact=matched(r)) for r in window],rows=[{k:int(r[k]) for k in fields} for r in window],warning="The direct replay observed the recorded life crossing and following phase. The intermediate original state at one or more exact ticks could not be corroborated, so this is unqualified for the full transition.")
    return dict(seed=hp["seed"],source_transfer_sha256=hp["source_transfer_sha256"],observed_first_id3_tick=first,first_nonspell_timer_expiry=witness,first_nonspell_life_threshold=life_witness,partial_life_callback_trajectory=life_partial,interpretation="The two ticks before the phase reset must show native attack ages 2399 and 2400, positive HP above the life trigger, then a zeroed timer and fixed 1700 HP in script 42, followed by two active ID3 samples. Every one of these five samples must match original input, resources, score and pose. Null denotes no such proven event.")

