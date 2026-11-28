"""Summarize first-wave physical starts, acquired anchors and full label support."""

import argparse
from collections import Counter
from pathlib import Path

from scripts.fit_th07_covariate_temporal_sft import dump
from scripts.fit_th07_visual_history_sft import load
from scripts.th07_retail_fragment_intake import require, sha


def count(rows):
    return dict(starts=len(rows), verified_anchor=sum(row["verified_anchor"] for row in rows),
                qualified_for_full_learner=sum(row["full_support"] for row in rows),
                disposition=dict(Counter(row["status"] for row in rows)))


def run(data, plan_path, output):
    plan = load(plan_path)
    digest = sha(plan_path)
    ledgers = {host: data / host / "host-intake.json" for host in ("accelerator", "endeavor")}
    cases = {}
    for host, path in ledgers.items():
        signed = load(path)
        require(signed["immutable_plan"] == digest, "Changed original host enrollment")
        for row in signed["sources"]:
            cases[row["seed"]] = (host, row)
    audit = []
    for case in plan["anchors"]:
        host, row = cases[case["credit_id"]]
        status = row["status"]
        require(host == case["host"] and status in ("admitted", "no-anchor", "no-eligible-anchor", "incomplete-native-branches"),
                "Native source missing or not closed")
        require(len(row["archive_sha256"]) == 64, "Native archive digest missing")
        report_file = data / host / row["report"]
        require(sha(report_file) == row["report_sha256"], "Native report digest missing or changed")
        audit.append(dict(case, status=status, verified_anchor=status in ("admitted", "incomplete-native-branches"),
                          full_support=status == "admitted", archived_native_source_sha256=row["archive_sha256"],
                          physical_report_sha256=row["report_sha256"]))
    result = dict(role="physical coverage audit for fixed-clock sampling", registration_sha256=digest,
                  whole_wave=count(audit), host_ledgers={host: sha(p) for host,p in ledgers.items()},
                  cases=audit, by_original_clock={str(t):count([r for r in audit if r["tick"]==t]) for t in sorted({r["tick"] for r in audit})},
                  by_host={host:count([r for r in audit if r["host"]==host]) for host in ledgers},
                  counts_complete_sources_only=True,
                  interpretation="All sources use dispatch-selected clocks. A comparison to contact-triggered source admission is unavailable. "
                                 "Missing outcomes stay unknown and no incomplete action matrix enters the registered learner.")
    dump(output, result)
    print(result["whole_wave"], result["by_original_clock"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "plan_path", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
