"""Count direct contacts after registered clocks in earlier, disjoint TRAIN credits."""

import argparse
from pathlib import Path

from scripts.fit_th07_covariate_temporal_sft import dump
from scripts.fit_th07_visual_history_sft import load
from scripts.th07_retail_fragment_intake import PARENT, require, sha


def profile(source):
    rollouts = load(source)
    credits = rollouts["sources"]
    require(rollouts["parent_sha256"] == PARENT and len(credits) == 21
            and len({run["seed"] for run in credits}) == len(credits), "Unexpected historical root cohort")
    comparisons = []
    for anchor in [1200, 2200, 3200, 4200]:
        observed = [run for run in credits if run["stage1_end_tick"] >= anchor]
        eligible_events = {}
        for run in observed:
            ticks = [event["contact_tick"] for event in run["onsets"] if anchor + 4 < event["contact_tick"] <= anchor + 160]
            if ticks:
                eligible_events[str(run["seed"])] = sorted(ticks)
        comparisons.append(dict(anchor_tick=anchor, prior_credits_reaching_clock=len(observed),
                                credits_with_direct_contact=len(eligible_events), direct_contact_ticks_by_credit=eligible_events))
    return dict(source_report_sha256=sha(source), parent_sha256=PARENT, source_training_credits=len(credits),
                horizon_native_ticks=[5, 160], comparisons=comparisons,
                role="historical TRAIN scheduling screen only. Prior actor may independently use Bomb. "
                     "At-risk state, opening dispatch coverage, and exact new prefix clock qualify each new branch separately.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dump(args.output, profile(args.source))
