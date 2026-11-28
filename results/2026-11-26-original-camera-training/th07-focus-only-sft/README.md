# TH07 Normal Focus-only supervised fit

Eight authenticated Japanese retail 1.00b Normal Reimu A replay authors contributed 20,444 playable Stage 1 camera decisions. Each decision contains the original grayscale crop and its causal four-native-tick difference. The label is the Focus key at the next native tick. Each fold trains on seven TRAIN authors and scores the eighth. The common base actor is the frozen six-game PPO parent `a6e1dec1`.

| Author macro average | Frozen parent | Target marginal | Parent + scalar | Parent + visual residual |
|---|---:|---:|---:|---:|
| Focus log loss | 0.3680 | 0.7153 | 0.2604 | 0.1664 |
| Focus Brier score | 0.1161 | 0.2608 | 0.0724 | 0.0452 |
| Mean Focus probability before tick 2000 | 28.49% | 41.63% | 11.65% | 2.45% |
| Mean Focus probability from tick 2000 | 64.32% | 41.63% | 48.73% | 51.29% |

The human author-macro Focus rate was 0.18% before tick 2000 and 51.45% later. The visual residual beat the scalar control on log loss for all eight authors. The export changed one positive Focus logit row. Movement, Shoot, Bomb, value and Focus-off outputs were bitwise identical on 643 sampled authentic cameras. The CPU fit took 180.1 seconds including the input encoder, eight folds and both exports.

The source epochs are aligned by trial tick only in evaluation. The deployed policy receives the same camera tensor as its parent. Four new same-host parent and visual-residual pairs are registered for TH07 Normal Game Start. Original game RNG is independent across credits and the actor seed is shared within each pair. A residual can match human Focus labels and still hurt dodge performance when paired with previously trained movement.

The accompanying fit report records the source index hashes, all folds, losses and checkpoint digests. The actual native pilot registration is in `original-registration.json`. A previous launch stopped before feature extraction after resolving the wrong read-only path for the archived first cohort. The successful fit used the exact signed archives and the same predeclared protocol.
