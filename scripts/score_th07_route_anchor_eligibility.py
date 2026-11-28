"""Screen a second prospective clock using earlier original TRAIN states only."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.fit_th07_covariate_temporal_sft import dump
from scripts.fit_th07_live_rgb_contact_risk import load_source
from scripts.fit_th07_visual_history_sft import load
from scripts.th07_retail_fragment_intake import require, sha


def run(data, output):
    roster = data / "th07-live-rgb-risk-full-roster.json"
    cases = [r for r in load(roster)["cases"] if r["risk_role"] == "train"]
    checked = [load_source(data, row, with_images=False) for row in cases]
    contact_prior = data / "th07-contact-timed-ppo-root-four-host" / "report.json"
    play = load(contact_prior)["sources"]
    require(len(checked) == 8 and len(play) == 21, "Frozen original TRAIN source totals changed")
    clocks = []
    for t in sorted(set(range(2760, 3176, 4)) | {2200, 3200}):
        eligible = [r for r in checked if bool(np.any(r["tick"] == t))]
        hit = [r["seed"] for r in eligible if any(t+5 <= event <= t+160 for event in r["audit"]["physical_contact_ticks"])]
        other = [p["seed"] for p in play if p["stage1_end_tick"] >= t
                 and any(t+5 <= e["contact_tick"] <= t+160 for e in p["onsets"])]
        clocks.append(dict(clock=t, eligible_causal_risk_source_ids=[r["seed"] for r in eligible],
                           eligible_source_direct_contacts=hit, earlier_parent_credits_direct_contacts=other))
    selected = max((r for r in clocks if 2760 <= r["clock"] < 3176 and len(r["eligible_causal_risk_source_ids"]) >= 4),
                   key=lambda r: (len(r["eligible_source_direct_contacts"]), len(r["earlier_parent_credits_direct_contacts"]),
                                  len(r["eligible_causal_risk_source_ids"]), -abs(r["clock"]-3200)))
    historical = [e["contact_tick"] for p in play for e in p["onsets"] if e["contact_tick"] < 5800]
    top = Counter(t//60 for t in historical).most_common(3)
    report = dict(role="previous independent TRAIN selection, no scientific fork outcomes used", all_eight_camera_credits=[r["seed"] for r in checked],
                  roster_sha256=sha(roster), contact_prior_sha256=sha(contact_prior),
                  chosen_clock=selected, scored_clocks=clocks, historical_pre_letty_contact_count=len(historical),
                  top_three_clock_slices=[dict(native_start=t*60, native_end=t*60+59, contacts=n) for t,n in top],
                  top_three_contact_fraction=sum(n for _,n in top)/len(historical),
                  eligibility="Historic physically bound state0 and no active Bomb, exact native camera and future coverage.",
                  interpretation="Higher usable past state count for the prospective secondary clock. Keep all previously started credits untouched.")
    dump(output, report)
    print(selected, report["top_three_contact_fraction"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    run(options.data, options.output)
