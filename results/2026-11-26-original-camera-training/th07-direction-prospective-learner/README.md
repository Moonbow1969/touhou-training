# 261128 TH07 prospective direction-risk pilot

## Rolling update through 21769603

Adding the fifth original changed the comparison substantially. The visual hazard ranked safe–miss pairs correctly **43.6%** of the time, the direction-only prior **61.9%**, and the frozen parent **32.6%**. The visual Brier score rose to **.443** against **.249** for direction-only, and log loss rose to **2.138** against **.707**. At this cutoff, three of three completed prospective originals passed strict source checks, with both label classes in two. The combined development cohort contains **45** verified direction labels from five independent originals, with 32 misses by update 64.

![Original-source ranking and miss counts after the fifth TRAIN source](fit-through-21769603.png)

The next diagnostic compares the adjacent frame pair with a matched **224-feature** encoder that pools actual frame differences at lags of 4, 12 and 28 native updates. All five original states supplied contiguous, checksum-verified histories. The history fit starts at eight history-qualified original states. [Cohort through 21769603](cohort-through-21769603.json) · [Full results](fit-through-21769603.json) · [Intake receipt](21769603.json) · [Image-history audit](eligibility-through-21769603.json) · [History diagnostic source](../../../scripts/diagnose_th07_direction_history.py).

## First visual pilot through 21769602

The first visual hazard model scored **85.1%** on safe–miss pair ranking, compared with **83.5%** for the same-fold direction-only prior and **15.7%** for the frozen parent. The improvement over the nonvisual comparator came from one of three rank-evaluable originals. Probabilities got worse on this small sample. The visual model's source-average Brier score was **.207** versus **.191** for direction-only, and log loss was **1.211** versus **.675**. These results support collecting more independent original states before any runtime evaluation.

| Original TRAIN source left out | Visual rank | Direction-only rank | Frozen parent rank | Visual Brier | Direction-only Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| 21769533 | .800 | .750 | .050 | .121 | .198 |
| 21769535 | .825 | .825 | .350 | .189 | .202 |
| 21769601 | One label class | One label class | One label class | .286 | .267 |
| 21769602 | .929 | .929 | .071 | .233 | .095 |

The pilot used four original TRAIN credits, with nine verified direction branches from each. Each fold trained on three credits. The rank averages use the three sources with both miss and survival outcomes by update 64 and assign half credit to ties. Brier and log loss include all four sources. The folds leave every direction from one original together. Their shared training data and small source count limit the inference to this exploratory comparison.

![Original-source ranking and native miss counts at 64 and 160 updates](fit-through-21769602.png)

## Original acquisition through seed 21769602

Both of the first two prospects passed the complete original-state and input checks. One produced both label classes. The other had nine misses at +16 updates and byte-identical playfield images after the choice despite distinct consumed native masks. In 21769602, seven directions missed by 64. Up-right stayed alive through 160, while right missed at +114. The first two prospective sources supply 18 verified labels, 16 misses by 64 and 17 misses by 160. Start 21769603 was in progress at this cutoff.

The captured originals ran at **56.4 native updates per second** across 410.0 seconds of camera-timed interaction. Replaying before the intervention accounts for **95.0%** of the 23,136 recorded native updates. Listed save and restore operations added 165.2 seconds. Together these logs establish a lower bound of **32.0 seconds per verified direction** on this sequential path. Setup, archive transfer and the unlisted source restore add to the measured subtotal. [Signed eight-start roster](../th07-direction-prospective-roster/README.md) · [Acquisition counts and timing](acquisition-through-21769602.json) · [First intake receipt](21769601.json) · [Second intake receipt](21769602.json).

## Reproduce the offline fit

Unpack the four released original ZIPs into directories matching the `study` paths in the cohort. Extract each nested `*-evidence.tar.gz` in its corresponding directory. Put the preserved cohort JSON in a sibling diagnostics directory and use the a6e1 parent with SHA-256 `a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e`. The frozen input is the rendered gray playfield, its absolute difference from the adjacent original image and the RGB stock HUD. Both learned comparisons use the same label times, group weights and discrete hazard loss.

```bash
python -m scripts.train_th07_direction_safety "$DATA/cohort-through-21769602.json" \
  --manifest-sha256 b1c69135af57eeba20faf4e36276c9e4e10bce30be1481bc46f5a324b6c50135 \
  --parent "$PARENT_TS" --output "$DATA/replayed-fit.json"
```

[Cohort bindings](cohort-through-21769602.json) · [Full predictions and calibration](fit-through-21769602.json) · [Watch and intake source](../../../scripts/watch_th07_direction_cohort.py) · [Fit source](../../../scripts/train_th07_direction_safety.py) · [Figure source](../../../scripts/plot_th07_direction_cohort.py).

A fresh run rebuilt the four original directories from SHA-verified Release ZIPs and reproduced all 36 labels, aggregate rank scores and per-source calibration.

[Original 21769533](../th07-direction-snapshot-pilot/first-mixed-source/README.md) · [Original 21769535](../th07-direction-snapshot-pilot/second-mixed-source/README.md) · [Original 21769601 ZIP](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-direction-train-21769601.zip) · [Original 21769602 ZIP](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-direction-train-21769602.zip).
