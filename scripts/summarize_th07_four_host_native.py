"""Combine four independently registered host-matched original TH07 pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.th07_retail_fragment_intake import PARENT, require, sha


PRIMARY = "b091945e00d99b94b7715a440e65ecca9002e04767e21d338139a412a9b32504"
SECONDARY = "af9b37c461d8ae39165a711de625f73bc571491b4caad2ed3c46376985210d33"
ACTOR = "83be384516a27f82f0d22113fe13dccfbde82fad52239ccfbde97313fc02b2c8"
ARMS = ("parent", "contact")


def load(path):
    return json.loads(path.read_bytes())


def run(primary, secondary, output):
    require(sha(primary / "protocol.json") == PRIMARY and sha(secondary / "protocol.json") == SECONDARY,
            "One native held registration changed")
    primary_result = load(primary / "independent-results.json")
    secondary_result = load(secondary / "held-pairs.json")
    plan = load(primary / "protocol.json")
    models = {"parent": PARENT, "contact": ACTOR}
    require(plan["models"] == models and primary_result["protocol_sha256"] == PRIMARY, "Original roles or actors differ")
    rows = {}
    for host in ("accelerator", "endeavor"):
        signed = {}
        for lane in (r for r in plan["lanes"] if r["host"] == host):
            name = f"{lane['seed']}-{lane['arm']}.json"
            raw = primary / "independent-intake" / name
            row = load(raw)
            require(sha(raw) == primary_result["cases"][name] and row["qualified"] and row["physical_endpoint_verified"]
                    and row["role"] == "held" and row["sha256"] == models[lane["arm"]], "Primary original lacks exact proof")
            signed[lane["arm"]] = dict(ticks=row["stage1_native_ticks"], stage2=row["stage2_reached"], ending=row["ending"],
                                       bombs=row["native_bomb_units_spent"], stock=row["terminal_stock"], seed=row["seed"],
                                       pure_control=row["skipped_decisions"] == 0
                                       and row["pure_complete_windows"] == row["full_four_tick_windows"])
        rows[host] = signed
    for host in ("momentum", "entropy"):
        signed = {}
        for arm in ARMS:
            row = secondary_result["pairs"][host][arm]
            require(row["policy_sha256"] == models[arm] and row["status"] == "verified"
                    and row["continues"] == 0 and row["native_consumed_decisions"] == row["actions"],
                    "Secondary original lacks physical action proof")
            signed[arm] = dict(ticks=row["native_stage1_ticks"], stage2=row["stage2"],
                               ending=row["original_outcome"] == "ending", bombs=row["actual_bombs"],
                               stock=row["terminal_stock"], seed=row["seed"],
                               pure_control=row["skipped"] == 0
                               and row["native_exact_four_windows"] == row["native_complete_windows"])
        rows[host] = signed
    differences = np.asarray([p["contact"]["ticks"] - p["parent"]["ticks"] for p in rows.values()])
    samples = differences[np.random.default_rng(21770891).integers(0, len(rows), size=(20000, len(rows)))]
    result = dict(role="independent held original", models=models, primary_result_sha256=sha(primary / "independent-results.json"),
                  secondary_result_sha256=sha(secondary / "held-pairs.json"), physical_pairs=rows,
                  candidate_minus_parent_mean_native_ticks=float(differences.mean()),
                  bootstrap_95=np.quantile(samples.mean(1), [.025, .975]).tolist(),
                  results={arm: dict(reached_stage2=sum(p[arm]["stage2"] for p in rows.values()),
                                     full_endings=sum(p[arm]["ending"] for p in rows.values()),
                                     real_bombs=sum(p[arm]["bombs"] for p in rows.values()),
                                     final_total_remaining_spares=sum(p[arm]["stock"][0] for p in rows.values()),
                                     final_total_remaining_bombs=sum(p[arm]["stock"][1] for p in rows.values()))
                           for arm in ARMS})
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "secondary", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
