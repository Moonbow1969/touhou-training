"""Account for the original TH07 Focus pilot and its prespecified continuation gate."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.score_th07_stage1_movement_native import FOCUS_ARMS, FOCUS_SEEDS, load, require, save, sha


def pooled(rows, segment, key):
    valid = [row[segment] for row in rows if row.get(segment)]
    ticks = sum(row["native_words"] for row in valid)
    return dict(ticks=ticks, numerator=sum(row[key] for row in valid),
                rate=sum(row[key] for row in valid)/ticks if ticks else None)


def arm(rows):
    exact = [r for r in rows if r["qualified"]]
    known = [r for r in rows if r["physical_endpoint_verified"]]
    deaths = sum(row["stage1_deaths"] for row in known)
    ticks = sum(row["stage1_playable_native_ticks"] for row in known)
    return dict(original_credits=len(rows), with_verified_endpoint=len(known), exact=len(exact),
                stage2=sum(r["stage2_reached"] for r in known), ending=sum(r["ending"] for r in known),
                visible_letty=sum(bool(r.get("letty_name_witness")) for r in exact),
                stage1_playable_ticks=ticks, stage1_deaths=deaths,
                deaths_per_1000_playable_ticks=1000*deaths/ticks if ticks else None,
                early_focus=pooled(exact, "focus_early_native_inputs", "focus"),
                early_move=pooled(exact, "focus_early_native_inputs", "movement"),
                after_letty_focus=pooled(exact, "after_visible_letty", "focus"),
                early_deaths=sum(sum(r["native_stage_tick"] < 2000 for r in row["death_events"] if r["stage"] == 1)
                                 for row in exact),
                bomb_units=sum(r["stage1_native_bomb_units_spent"] for r in known),
                terminal_stock=[r["terminal_stock"] for r in known])


def compute(study, digest):
    source = study / "protocol.json"
    require(sha(source) == digest, "Native Focus roster changed")
    plan = load(source)
    scores = study / "independent-intake"
    index = load(scores / "index.json")
    require(index["complete"] and index["protocol_sha256"] == digest and index["known"] == 8,
            "Original Focus pilot roster is still incomplete")
    rows = []
    for item in index["rows"]:
        path = scores / item["file"]
        require(sha(path) == item["sha256"], "Original Focus scorer receipt changed")
        rows.append(load(path))
    by_arm = {name:arm([row for row in rows if row["arm"] == name]) for name in FOCUS_ARMS}
    require({(r["seed"], r["arm"]) for r in rows} == {(s, a) for s in FOCUS_SEEDS for a in FOCUS_ARMS},
            "Duplicate or missing assigned Focus pilot original")
    parent, focus = by_arm["parent"], by_arm["focus"]
    p, f = parent["deaths_per_1000_playable_ticks"], focus["deaths_per_1000_playable_ticks"]
    ratio = f / p if f is not None and p else None
    thresholds = plan["followup_gate"]
    checks = dict(exact=parent["exact"] == focus["exact"] == 4,
                  early_focus=focus["early_focus"]["rate"] is not None and focus["early_focus"]["rate"] <= thresholds["early_focus_max"],
                  after_letty_focus=focus["after_letty_focus"]["rate"] is not None and focus["after_letty_focus"]["rate"] >= thresholds["focus_after_visible_letty_min"],
                  letty=focus["visible_letty"] >= parent["visible_letty"],
                  hazard=ratio is not None and ratio <= thresholds["stage_one_deaths_per_tick_ratio_max"])
    return dict(protocol_sha256=digest, original_index_sha256=sha(scores / "index.json"),
                arms=by_arm, death_rate_ratio=ratio, continuation_checks=checks,
                qualifies_for_independent_confirmation=all(checks.values()), original_rows=rows)


def plot(result, file):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    arms = result["arms"]
    early = [arms[name]["early_focus"]["rate"] for name in FOCUS_ARMS]
    late = [arms[name]["after_letty_focus"]["rate"] for name in FOCUS_ARMS]
    for i, color in enumerate(("#758290", "#235887")):
        for j, rates in enumerate((early, late)):
            if rates[i] is not None:
                left.bar(j-.18+i*.36, rates[i]*100, width=.33, color=color,
                         label=("Frozen parent", "Focus SFT")[i] if j == 0 else None)
            else:
                left.text(j-.18+i*.36, 1, "n/a", ha="center", va="bottom", fontsize=8)
    left.set(xticks=(0,1), xticklabels=("Ticks 0–1999", "From visible Letty"),
             ylim=(0, 100), ylabel="Native Focus key (%)", title="A. Consumed keys on exact originals")
    left.legend(frameon=False)
    for seed in FOCUS_SEEDS:
        rows = {r["arm"]:r for r in result["original_rows"] if r["seed"] == seed}
        pair = [rows[a] for a in FOCUS_ARMS]
        points = [(i,row["stage1_native_ticks"]) for i,row in enumerate(pair) if row["physical_endpoint_verified"]]
        if points:
            x, y = zip(*points)
            right.plot(x, y, "o-", color="#876349", alpha=.8)
            right.annotate(str(seed), (x[0],y[0]), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=8)
    right.set(xticks=(0,1), xticklabels=("Frozen parent", "Focus SFT"),
              xlim=(-.40, 1.22), ylabel="Stage 1 native tick reached", title="B. Native TH07 Normal Game Start")
    for host in (left, right):
        host.grid(axis="y", alpha=.22)
        host.spines[["top", "right"]].set_visible(False)
        host.set_axisbelow(True)
    fig.savefig(file, dpi=175)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("registration_sha256")
    args = cli.parse_args()
    result = compute(args.study, args.registration_sha256)
    save(args.study / "focus-native-summary.json", result)
    plot(result, args.study / "focus-native-paired.png")
    print(json.dumps({k:v for k,v in result.items() if k != "original_rows"}))
