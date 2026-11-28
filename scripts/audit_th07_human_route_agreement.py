"""Measure position agreement across signed TH07 retail Normal TRAIN authors."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.th07_retail_bank import training_stages
from scripts.th07_retail_fragment_intake import sha


TICKS_PER_BIN = 60
MIN_OBSERVATIONS_PER_BIN = 8
PLAYFIELD_WIDTH = 384
AGREEMENT_DISTANCE = PLAYFIELD_WIDTH / 4
AGREEMENT_FRACTION = .60


def audit(banks, output):
    positions = {}
    for study, source, digest in banks:
        for stage in training_stages(study, source, digest, stage_number=1, optimizer_cap=False):
            if stage.author.casefold() in positions:
                raise ValueError("A TRAIN author appears in more than one bank")
            ticks = stage.native_tick
            cells = ticks // TICKS_PER_BIN
            positions[stage.author.casefold()] = {
                int(cell): np.median(stage.xy[cells == cell], axis=0)
                for cell in np.unique(cells) if np.count_nonzero(cells == cell) >= MIN_OBSERVATIONS_PER_BIN
            }
    if len(positions) != 8:
        raise ValueError("Expected exactly eight unique signed TRAIN authors")
    shared = set.intersection(*(set(author) for author in positions.values()))
    upper = np.triu_indices(len(positions), k=1)
    rows = []
    for cell in sorted(shared):
        points = np.stack([author[cell] for author in positions.values()])
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)[upper]
        rows.append(dict(tick_start=cell*TICKS_PER_BIN, tick_stop=(cell+1)*TICKS_PER_BIN,
                         median_pair_distance=float(np.median(distances)), unique_pairs=len(distances)))
    if not rows:
        raise ValueError("No common bins with qualified original coordinates")
    count = sum(row["median_pair_distance"] < AGREEMENT_DISTANCE for row in rows)
    document = dict(role="train", title="TH07 retail 1.00b", shot="Normal Reimu A", stage=1,
                    code_sha256=sha(Path(__file__)), bank_sha256=[bank[2] for bank in banks], authors=len(positions),
                    method="Median authentic native XY per author per fixed 60-tick bin, then median Euclidean distance across all 28 author pairs. Require eight or more observed rows for every author. Do not interpolate absent bins.",
                    bins_per_author={author:len(bins) for author,bins in positions.items()},
                    qualified_common_bins=len(rows), median_distance_threshold_pixels=AGREEMENT_DISTANCE,
                    bins_below_threshold=count, observed_fraction=count/len(rows), minimum_fraction=AGREEMENT_FRACTION,
                    passes_human_agreement_gate=count/len(rows) >= AGREEMENT_FRACTION, rows=rows)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({key:value for key,value in document.items() if key != "rows"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank", nargs=3, required=True, action="append", metavar=("STUDY", "SOURCE", "SHA256"))
    args = parser.parse_args()
    audit(args.bank, args.output)
