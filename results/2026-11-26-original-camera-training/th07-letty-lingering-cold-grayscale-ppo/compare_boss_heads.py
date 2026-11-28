"""Describe how a learned candidate changes action probabilities on signed TRAIN original cameras."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_th07_normal_letty_reach import load
from scripts.th07_retail_fragment_intake import PARENT, require, sha
from scripts.th08_camera_history import reconstruct
from scripts.train_full_resolution_camera_ppo import logits_on


LABELS = ("movement", "focus", "shoot", "bomb")


def run(index, parent, proposal, destination):
    torch.set_num_threads(2)
    manifest = load(index)
    require(manifest["complete"] and manifest["role"] == "train" and sha(parent) == PARENT, "Expected exact boss TRAIN only")
    actors = [torch.jit.load(str(path), map_location="cpu").eval() for path in (parent, proposal)]
    measures = {key: [] for key in ("first_spell", "second_nonspell", "final_spell", "prior_32_ticks_to_stocked_loss")}
    for row in manifest["rows"]:
        path = index.parent / row["file"]
        audit_path = index.parent / row["physical_audit"]
        require(sha(path) == row["sha256"] and sha(audit_path) == row["physical_audit_sha256"], "The source decision snapshot changed")
        audit = load(audit_path)
        with np.load(path, allow_pickle=False) as original:
            camera, ticks, stocks = original["frames"], original["native_tick"], original["bombs"]
        source = torch.from_numpy(reconstruct(camera, 0, len(camera), 1))
        policy = [logits_on(actor, source, "cpu")[:-1] for actor in actors]
        ns2, last = row["original_second_nonspell_tick"], row["original_final_spell_tick"]
        relevant = np.zeros(len(ticks), dtype=bool)
        for hit in audit["death_events"]:
            if hit["prior_bombs"] > 0:
                relevant |= (ticks.astype(np.int64) >= hit["tick"] - 32) & (ticks < hit["tick"])
        labels = ((ticks < ns2), (ticks >= ns2) & (ticks < last), (ticks >= last), relevant)
        for name, condition in zip(measures, labels, strict=True):
            select = torch.from_numpy(condition & (stocks > 0))
            if not select.any():
                continue
            means, losses = [], []
            for old, new in zip(*policy, strict=True):
                p, q = old[select].softmax(1), new[select].softmax(1)
                means.append([p.mean(0).tolist(), q.mean(0).tolist()])
                losses.append(float((p * (old[select].log_softmax(1) - new[select].log_softmax(1))).sum().mean()))
            measures[name].append(dict(seed=row["seed"], native_cameras=int(select.sum()),
                                       mean_probability_by_head=dict(zip(LABELS, means, strict=True)),
                                       kl_by_head=dict(zip(LABELS, losses, strict=True))))
    summary = {}
    for phase, rows in measures.items():
        counts = np.array([row["native_cameras"] for row in rows])
        probabilities = np.array([row["mean_probability_by_head"]["bomb"] for row in rows])
        summary[phase] = dict(cameras=int(counts.sum()), contributing_credits=len(rows),
                              parent_probability=float(np.average(probabilities[:, 0, 1], weights=counts)),
                              candidate_probability=float(np.average(probabilities[:, 1, 1], weights=counts)))
    report = dict(roster_sha256=sha(index), train_only=True, parent_sha256=sha(parent), candidate_sha256=sha(proposal),
                  scope="Forecast on the very same behavior-policy training cameras conditional on native Bomb stock. The original never played these trajectories under the candidate.",
                  by_phase=summary, per_credit=measures)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("index", "parent", "proposal", "destination"):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    run(args.index, args.parent, args.proposal, args.destination)
