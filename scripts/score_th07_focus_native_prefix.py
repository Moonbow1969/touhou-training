"""Score same-state TH07 Focus branches through a common unassisted damage prefix."""

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from scripts.th07_retail_fragment_intake import require, sha


def branch_data(source, name):
    with tarfile.open(fileobj=io.BytesIO(source.extractfile(f"{name}/raw.tgz").read()), mode="r:gz") as inner:
        health = np.loadtxt(inner.extractfile("./health.csv"), dtype=np.int64, delimiter=",", ndmin=2)
        phase = np.frombuffer(inner.extractfile("./phase-native.bin").read(), dtype="<i4").reshape(-1, 25)
    require(health.shape[1] == 5 and len(health) > 1 and np.all(np.diff(health[:, 0]) == 4),
            f"Unexpected health observation cadence in {name}")
    start, end = health[0, 0], health[-1, 0]
    native = phase[start:end + 1]
    require(np.array_equal(native[:, 0], np.arange(start, end + 1)) and np.all(native[:, 23] == 1)
            and np.all(native[:, 24] == 0), f"Incomplete or disputed native phases in {name}")
    bomb = (native[:, 12] != 0) | (native[:, 6] < native[0, 6])
    contact = (native[:, 4] & 2) != 0
    cutoff = bomb | contact | (native[:, 9] != 0) | (native[:, 7] != native[0, 7])
    events = {"last_hit_points": int(health[-1, 2])}
    for field, mask in (("first_bomb_tick", bomb), ("first_contact_bit_tick", contact),
                        ("first_screened_native_tick", cutoff)):
        observed = native[mask, 0]
        events[field] = int(observed[0]) if len(observed) else None
    return health, native, events


def score(archive, arms):
    with tarfile.open(archive, mode="r:gz") as source:
        branches = {arm: branch_data(source, arm) for arm in arms}
    openings = [tuple(health[0]) for health, _, _ in branches.values()]
    require(len(set(openings)) == 1, "Health witnesses disagree at the shared physical anchor")
    start = openings[0][0]
    stop = min(events["first_screened_native_tick"] or int(health[-1, 0])+1
               for health, _, events in branches.values())
    clock = np.arange(start, stop, 4)
    require(len(clock) >= 2, "Insufficient common four-tick health points before screening")
    result = {}
    for arm, (health, native, events) in branches.items():
        shared = health[:len(clock)]
        require(np.array_equal(shared[:, 0], clock) and len(set(shared[:, 1])) == 1
                and len(set(shared[:, 3])) == 1 and np.all(np.diff(shared[:, 4]) == 4)
                and np.all(np.diff(shared[:, 2]) <= 0), f"Unusable same-entity health observations in {arm}")
        native_prefix = native[1:int(clock[-1] - start)+1]
        result[arm] = dict(events, end_hit_points=int(shared[-1, 2]),
                           native_applied_focus=int(((native_prefix[:, 2] & 4) != 0).sum()),
                           native_applied_shoot=int(((native_prefix[:, 2] & 1) != 0).sum()),
                           net_damage=int(shared[0, 2] - shared[-1, 2]))
    return {"archive_sha256": sha(archive), "source_count": 1, "native_tick_start": int(start),
            "native_tick_last_health": int(clock[-1]), "common_intervened_ticks": int(clock[-1] - start),
            "initial_hit_points": int(openings[0][2]), "first_screened_native_tick": stop,
            "damage_witnesses_per_arm": len(clock), "closed_loop_arms": result,
            "interpretation": "Common prefix of the same-state interventions before any arm records a new bomb, "
                              "contact bit, miss, or nonzero player state. Movement and shooting still react to each arm's picture."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", default=("learned-focus", "focus-hold", "focus-clear"))
    args = parser.parse_args()
    result = score(args.archive, args.arms)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
