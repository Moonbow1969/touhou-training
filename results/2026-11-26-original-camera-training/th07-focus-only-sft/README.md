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

## Human route agreement

The same eight TRAIN authors contributed 128 common 60-tick bins with at least eight qualified coordinate samples for every author. Within each bin, use each author's median native position and then compute the median distance over the 28 author pairs. In 76/128 bins (59.38%), that distance was below 96 native pixels. At least 77 bins were required to advance to the death association test. See `author-route-agreement.json` for the bin results and source hashes.

## Original Normal Game Start

All eight games reached a verified original Game Over with zero continues. All eight passed strict original input and camera accounting. Accelerator and Endeavor each ran two parent/residual pairs. Both policies used their learned moves, Focus, Shoot, and Bomb outputs for the entire credit.

| Native result | Frozen parent | Visual Focus residual |
|---|---:|---:|
| Playable Stage 2 | 0/4 | 0/4 |
| Normal ending | 0/4 | 0/4 |
| Visible Letty | 1/4 | 1/4 |
| Stage 1 playable ticks | 20,826 | 19,108 |
| Stage 1 deaths | 12 | 12 |
| Deaths per 1,000 playable ticks | 0.576 | 0.628 |
| Consumed Focus, first 2,000 native ticks | 44.79% | 3.76% |
| Consumed movement, first 2,000 native ticks | 63.13% | 69.40% |
| Deaths within first 2,000 native ticks | 2 | 2 |
| Consumed Focus within 384 native ticks after visible Letty | 95.83% | 35.42% |
| Actual Bomb units spent | 30 | 28 |
| Total spares and Bombs at Game Over | 0 spares, 0 Bombs | 0 spares, 1 Bomb |

The four residual-minus-parent differences in Stage 1 tick reached were −1772, −3619, +671, and +3003. Mean difference was −429.25 ticks with a descriptive pair-bootstrap 95% interval of [−2695.5, +1837]. There was just one post-Letty Focus exposure per arm. The residual's death rate ratio was 1.090, and its post-Letty Focus was 35.42%. The predeclared threshold for another confirmation wave required a ratio at most 0.90 and post-Letty Focus at least 50%.

[Four paired results and original verification receipts](original-results/) · [Accelerator source records](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-normal-original-focus-only-accelerator.zip) · [Endeavor source records](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-normal-original-focus-only-endeavor.zip) · [First original pair, rendered at 1× from captured camera decisions and original end screens](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-normal-focus-first-pair.mp4)
