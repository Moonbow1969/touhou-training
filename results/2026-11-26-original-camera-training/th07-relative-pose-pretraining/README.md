# TH07 RGB pose initialization on disjoint older originals

The relative Movement learner's encoder and pose head were pretrained from 4,106 exact camera-position observations in six earlier original credits. Both fits used the same architecture, data selection, initialization, credit-balanced batches, and 800 optimizer steps. The comparison changes only the input from gray to RGB. Two earlier credits supplied 2,029 held camera observations. None of these eight credits is part of the new native direction cohort.

| Held original | Observations | Gray radial RMSE | RGB radial RMSE | RGB median error |
|---|---:|---:|---:|---:|
| 21771253 | 522 | 26.41 px | 11.52 px | 7.91 px |
| 21771353 | 1,507 | 89.31 px | 44.13 px | 12.69 px |
| Credit mean | | 57.86 px | 27.82 px | |

Training and verification took 24.16 s on the RTX 4070. RGB passed the preregistered initializer gate. The second held credit still has a 76.81 px 90th-percentile error. The saved RGB initializer contains only the visual encoder and pose head. Movement outcome training and any gameplay improvement need their own original-state evidence.

![Held original localization and pose training curves](pose-training-and-held.png)

[Frozen split and optimizer](protocol.json) · [Held credit metrics and source attestations](report.json) · [Fitted initializer receipt](initializer-receipt.json) · [Learner log](run.log)
