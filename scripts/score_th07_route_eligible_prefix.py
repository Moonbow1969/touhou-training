"""Check earlier stable clocks in the genuine prefixes of failed fixed-clock sources."""

import argparse
import json
from pathlib import Path
import tarfile

from scripts.fit_th07_covariate_temporal_sft import dump
from scripts.fit_th07_visual_history_sft import load
from scripts.th07_retail_fragment_intake import require, sha


def check(case, lookback):
    regimen = load(case / "registration.json")
    status = load(case / "disposition.json")
    archive = case / "no-anchor-source.tgz"
    require(status["anchored"] is False and status["eligible"] is False and sha(archive) == status["archive_sha256"],
            "Expected a source-signed native no-anchor episode")
    with tarfile.open(archive) as source:
        camera_rows = [json.loads(line) for line in source.extractfile("prefix/decisions.ndjson")]
    selected = []
    nominal = regimen["tick"]
    for row in camera_rows:
        now = row["tick"]
        pair = row.get("phase_pair", [])
        if not nominal-lookback <= now <= nominal or len(pair) != 2:
            continue
        prior, current = pair
        if (prior["tick"], current["tick"]) != (now-1, now):
            continue
        if (all(state["state"] == state["bomb_active"] == state["border"] == 0 for state in pair)
                and prior["misses"] == current["misses"] and row.get("message") == -1):
            selected.append(now)
    return dict(credit_id=regimen["seed"], nominal_clock=nominal, last_observed_clock=camera_rows[-1]["tick"],
                observation_window=[nominal-lookback, nominal], original_raw_sha256=status["archive_sha256"],
                stable_original_clocks=selected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("cases", type=Path, nargs="+")
    cli.add_argument("--lookback", type=int, default=160)
    args = cli.parse_args()
    evidence = [check(path, args.lookback) for path in args.cases]
    report = dict(role="retrospective scheduling diagnostic only", native_original_cases=evidence,
                  sources_with_earlier_candidate=sum(bool(r["stable_original_clocks"]) for r in evidence),
                  interpretation="The prefixes stopped at their fixed clocks. This counts earlier witnessed states. "
                                 "Later eligibility and all counterfactual outcomes are unmeasured.")
    dump(args.output, report)
    for row in evidence:
        print(row["credit_id"], row["stable_original_clocks"], flush=True)
