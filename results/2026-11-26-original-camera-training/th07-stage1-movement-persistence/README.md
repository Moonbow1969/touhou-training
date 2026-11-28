# Learning when to change direction in TH07 Normal

The previous movement-logit SFT did not materially change confirmed native movement dwell in the original Game Start comparison. This diagnostic changes the probability of keeping the last sampled direction while using the frozen camera model to choose a different one. It makes a fresh decision on every original camera observation. The only extra input is the policy's own preceding movement decision. Focus, Shoot, Bomb and value are unchanged.

The first fit used 7,481 strictly aligned, stable-window decisions from four TRAIN-only authors. Only windows whose original replay held one direction for each four-tick block were admitted. The learner propagated its own direction distribution for four decisions on actual contiguous replay screens and also fit the logged one-step transition. Fit plus four cross-validation runs took 82.58 seconds on CPU.

| Equal-weight mean of four TRAIN author folds | Frozen parent | Learned persistence |
| --- | --- | --- |
| Teacher-conditional direction NLL | 0.815 | 0.335 |
| Sampled change rate on fixed expert images | 49.4% | 8.6% |
| Dwell distribution KS distance to expert | 0.465 | 0.070 |

The experts changed direction at 5.7% of the admitted decisions. Some individual folds still overpredicted switches by more than 25%. The alternatives' relative probabilities given a switch are inherited exactly from the parent. These are fixed-image scores. An original Game Start is needed to check whether the persistence policy improves survival under its own camera stream.

The first export traced a fixed batch size and failed the nine-row reload check. The retry used the camera batch dimension dynamically and passed multi-row probability normalization and bitwise nonmovement-head checks. The first fit and its export error are retained with the successful weights and logs.

[Source fit and author-fold results](four-author-batch-safe/report.json) · [Prior original movement SFT comparison](../th07-stage1-movement-native/)
