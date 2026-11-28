# 261128 TH07 original direction-risk diagnostic

A direction prior fitted on one original TRAIN state ranked safer directions above directions that caused a miss in **70%** of pairs on the other state, averaged over both folds. The frozen parent's movement preference scored **20%** on those pairs. Chance is **50%**. Each fold had one training image, so its visual coefficients stayed exactly zero. This measures transfer of direction preferences between two selected states. Evidence for visual conditioning requires variation across the states available to each training fold.

| Evaluation TRAIN original | Safe/miss directions at 64 ticks | Direction prior | Frozen parent | Chance | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 21769533 | 4/5 | .675 | .050 | .500 | .216 | 1.401 |
| 21769535 | 4/5 | .725 | .350 | .500 | .215 | 1.050 |

The model predicted 6.6–7.3% miss risk in the lowest-risk bin. One of its four directions missed by tick 64 in each state, an observed fraction of 25%. The common train-fold miss fraction of 5/9 gives a constant predictor Brier score of .247 and log loss of .687. The fitted prior improved Brier loss on these two states and assigned too little probability to the unexpected misses. The calibration curves contain nine directions per state.

![Safe-versus-miss ranking and risk calibration by original TRAIN state](grouped-direction-risk.png)

## What the original game measured

Each source was a separate TH07 retail 1.00b Normal Lingering Cold practice credit with zero spare lives and zero Bombs at the selected state. A preregistered lookback selected the intervention 33 or 48 native ticks before a witnessed miss under the frozen parent. The same snapshot and pre-intervention controls reproduced the same image across all arms. A forced direction lasted eight verified game updates, after which the frozen parent resumed control. Duplicate neutral arms verified repeatability and supplied no extra training row.

Of 18 qualified directions, ten missed by update 64. Two more in source 21769533 missed at +131 and +140. The remaining six reached +160 without a miss. Up survived +160 on 21769533 and missed at +30 on 21769535. The direction counts share two underlying states. Their results apply to these selected practice states. The game continued to use the frozen parent throughout this offline study.

## Reproduce

The learner consumes exact original 112×96 gray and adjacent-frame absolute difference plus the captured 3×16×64 RGB stock HUD. It fits discrete-time hazards in eight-update bins. The verified original miss time supplies the event bin, and survival through 64 supplies a right-censored label. Every direction from an original source stays in the same fold. The original policy's movement logits supply its ranking, and its other heads remain part of the original branch collection policy.

Place the published `cohort.json` in a working directory next to the two source directories named in its `study` fields. Unzip each original source into its named directory, then extract its nested `*-evidence.tar.gz` files in place so the branch directories are beside those archives. Use the parent TorchScript with SHA-256 `a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e`. The CLI checks archive, source, camera and prior hashes before fitting.

```bash
python -m scripts.train_th07_direction_safety "$DATA/cohort.json" \
  --manifest-sha256 0d68a55b16d5e8843511acc8378cf476a0d6bdd81ad8a5d558947a7c2574169c \
  --parent "$PARENT_TS" --output "$DATA/reproduced-fit.json"
```

An isolated run rebuilt the dataset from the two Release ZIPs and reproduced all 18 native labels and the aggregate metrics. Separate CPU fits differed by at most `3.0e-7` in individual frozen parent logits. [Cohort and hashes](cohort.json) · [Exact metrics and predictions](fit.json) · [Original 21769533 evidence](../th07-direction-snapshot-pilot/first-mixed-source/README.md) · [Original 21769535 evidence](../th07-direction-snapshot-pilot/second-mixed-source/README.md) · [Learner source](../../../scripts/train_th07_direction_safety.py).
