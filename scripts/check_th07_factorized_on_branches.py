"""Reweight verified 8-tick direction interventions for a frozen shadow policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.fit_th07_focus_only import write
from scripts.th07_retail_fragment_intake import PARENT, require, sha
from scripts.train_th07_direction_safety import paired_source_interval, verify_binding


def score(manifest, manifest_sha256, parent, candidate, shadow_receipt, output):
    receipt = json.loads(shadow_receipt.read_bytes())
    require(sha(manifest) == manifest_sha256 and sha(parent) == PARENT
            and sha(candidate) == receipt["checkpoint_sha256"], "Original cohort or actor changed")
    roster = json.loads(manifest.read_bytes())
    require(roster["role"]=="train" and roster["parent_sha256"]==PARENT,"Original offline branch role changed")
    data = [verify_binding(row,manifest.parent) for row in roster["rows"]]
    require(len(data)==10 and len({r["group"] for r in data})==10,"Expected ten independently admitted sources")
    torch.set_num_threads(1)
    parents = torch.jit.load(str(parent),map_location="cpu").eval()
    challengers = torch.jit.load(str(candidate),map_location="cpu").eval()
    x = torch.from_numpy(np.stack([r["x"] for r in data])).float()/255
    with torch.inference_mode():
        baseline = parents(x)[0].double().softmax(1)
        new = challengers(x)[0].double().softmax(1)
    results = {}
    for horizon in (64,160):
        scores = []
        for i,source in enumerate(data):
            survives = []
            for event in source["followup"]:
                miss = event["first_native_miss_relative_tick"]
                observed = event["observed_native_ticks"]
                require((miss is not None and miss <= horizon) or observed >= horizon,
                        "A potential original branch outcome was unavailable for this horizon")
                survives.append(miss is None or miss > horizon)
            y = torch.as_tensor(survives,dtype=torch.float64)
            a,b = float(baseline[i] @ y),float(new[i] @ y)
            scores.append(dict(seed=source["seed"],native_tick=source["tick"],survives=survives,
                               parent_probability_by_direction=baseline[i].tolist(),
                               factorized_probability_by_direction=new[i].tolist(),
                               parent_intervention_survival_probability=a,
                               factorized_intervention_survival_probability=b,delta=b-a))
        differences = [row["delta"] for row in scores]
        results[str(horizon)] = dict(parent_mean=float(np.mean([r["parent_intervention_survival_probability"] for r in scores])),
                                     factorized_mean=float(np.mean([r["factorized_intervention_survival_probability"] for r in scores])),
                                     difference=paired_source_interval(differences),
                                     sources_worse=sum(d < -1e-12 for d in differences), sources=scores)
    report = dict(role="train diagnostic",cohort_sha256=manifest_sha256,parent_sha256=PARENT,
                  candidate_sha256=sha(candidate),shadow_receipt_sha256=sha(shadow_receipt),
                  intervention="Direction chosen once and held for two existing four-tick decisions. Other keys and all subsequent actions are from the frozen parent.",
                  result_by_native_horizon=results)
    write(output,report)
    print(json.dumps({h:{k:v for k,v in row.items() if k!="sources"} for h,row in results.items()}),flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest",type=Path)
    cli.add_argument("manifest_sha256")
    for name in ("parent","candidate","shadow_receipt","output"):
        cli.add_argument(name,type=Path)
    score(**vars(cli.parse_args()))
