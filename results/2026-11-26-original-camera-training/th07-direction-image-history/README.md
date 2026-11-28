# 261128 TH07 original image-history comparison

## Completed roster through 21769608

The last qualified original reversed the eight-source improvement. Across nine independent TRAIN originals, the matched adjacent model ranked **51.6%** of safe–miss pairs correctly, longer history **46.8%**, and the direction-only prior **61.5%**. The history-minus-adjacent difference was **−4.7 percentage points**, with a source-paired descriptive 95% interval of **−17.1 to +6.9 points** across eight rank-evaluable originals. Log loss increased from **3.187** with adjacent frames to **4.047** with longer history. The direction-only prior reached **.730** log loss.

| Input | H64 safe–miss rank | H64 Brier | H160 rank from fixed H64 predictions |
| --- | ---: | ---: | ---: |
| Adjacent pair | .516 | .397 | .502 |
| History at 4, 12 and 28 updates | .468 | .429 | .496 |
| Direction-only prior | .615 | .262 | .562 |

![Final original-source history comparisons after 21769608](history-through-21769608.png)

Seven of eight prospectively assigned originals passed all native source checks, and six of those seven had both label classes by update 64. Original 21769607 was retained as a technical exclusion, and the signed continuation authorized the unstarted 21769608. Combined with the two legacy TRAIN originals, the final analysis uses **81 exact directions**, with 48 misses by update 64 and 55 by update 160. The near-term result remains sensitive to the particular original states used for training. [Complete roster audit](roster-close-through-21769608.json) · [Technical exclusion and continuation](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-direction-607-technical-608-continuation) · [Final fold predictions](history-through-21769608.json) · [H160 sensitivity](horizon-through-21769608.json) · [Final cohort and hashes](cohort-through-21769608.json) · [Phase-aware follow-up design](../th07-direction-phase-train/README.md).

A second CPU run reproduced the history and prior rank scores. Near-equal probability order changed the adjacent score from .516 to .507. Both runs gave ranks .490, .465 and .615 for adjacent, history and direction-only with a `1e-5` tie tolerance. [Final precision check](precision-check-through-21769608.json).

For the final fit, use `cohort-through-21769608.json` with SHA-256 `e7a54d049509b80dcfaba47eaa73f5a499b35b762e64751714416f5ab04eb9b4` in the reproduction command below.

## Earlier eight-source cutoff

On eight independent original TRAIN states, the longer-history model ranked safe and miss directions correctly **61.9%** of the time across the seven states with both labels. The matched adjacent-frame model scored **54.3%**, and the direction-only prior scored **72.3%**. Longer history improved ranking over adjacent frames in this experiment. The direction-only prior retained the best ranking and probability errors. The cohort supports an offline comparison of the encoders on selected practice states.

| Input | H64 safe–miss rank | Brier | Log loss |
| --- | ---: | ---: | ---: |
| Adjacent pair | .543 | .345 | 2.366 |
| History at 4, 12 and 28 updates | .619 | .334 | 2.584 |
| Direction-only prior | .723 | .229 | .674 |

![Pair ranking by source and probability errors for the three input conditions](history-through-21769606.png)

## Real images and fixed capacity

Each source contributes nine verified directions from one exact original TH07 Normal practice state. All eight sources provide contiguous original grayscale frames from 28 native ticks before the intervention through the intervention camera. The current image is paired with absolute differences from the real frames at lags 4, 12 and 28. A frozen encoder builds three visual representations and combines them with weights .50, .30 and .20. The adjacent model uses the lag-4 representation alone. Both visual models use the same photographed stock HUD and 224 fitted features. Their holdout source, hazard bins, optimizer, event labels and censored observations match. The direction-only model fits the same event model from direction and elapsed time.

The rolling evaluator batches only adjacent frames and the matched experiment batches all three image lags together. Their adjacent models differed in exact ordering of nearly equal probabilities on one source. When treating probability differences up to `1e-5` as ties, both adjacent scores were **.546**. On those same labels the history score was **.626** and the prior **.723**. The maximum probability shift between the adjacent runs was `.000462`. [Exact near-tie sensitivity](tie-and-horizon-through-21769606.json).

The 72 native directions yielded 44 misses by update 64 and another seven by update 160. Keeping the fitted H64 predictions and evaluating against H160 outcomes gave ranks **.568**, **.649** and **.676** for adjacent, history and direction-only under the same tie rule. The apparent short survival of seven directions was a delay beyond the first scoring window. The game used the frozen parent throughout acquisition.

## Reproduce

Unpack the archived originals into the source directories named in the cohort's `study` fields and expand each source directory's nested evidence TAR files in place. Put the cohort JSON in a sibling working directory and verify the a6e1 parent SHA-256 `a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e`.

```bash
python -m scripts.diagnose_th07_direction_history "$DATA/cohort-through-21769606.json" \
  --manifest-sha256 b73e2ffc1dca0ae2e1343b66f7868b5236f737c675b255ad0a215823d1acaf87 \
  --parent "$PARENT_TS" --output "$DATA/reproduced-history.json"
```

[Exact branch and cohort bindings](cohort-through-21769606.json) · [Fold predictions and original history audit](history-through-21769606.json) · [History verifier and learner](../../../scripts/diagnose_th07_direction_history.py) · [Figure source](../../../scripts/plot_th07_direction_history.py) · [Prospective source registration](../th07-direction-prospective-roster/README.md) · [Legacy original evidence index](../th07-direction-snapshot-pilot/README.md).

A second independent CPU process reproduced the complete history JSON byte-for-byte with SHA-256 `47bf6eef47470f31c2e6a04e2f79c10f7a8fad714f3e8a774666314c9c1be434`.
