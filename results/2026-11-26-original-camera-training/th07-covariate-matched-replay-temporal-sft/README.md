# TH07 replay-matched covariate weighting

Seven source-verified ordinary TH07 retail Normal policy credits were replayed with the optical transform used for eight human authors. The collector retained 10,430 camera observations and qualified 9,765 action windows. The temporal learner used 9,637 exact agent histories and 18,014 exact human histories. It used actions only as human imitation targets. Each of eight folds held out a whole human author and one entire policy credit.

| Policy-camera condition | Independent agent sources | Held human-versus-agent AUROC | Wide joint NLL, uniform → weighted | Authors with ≥3% gain |
|---|---:|---:|---:|---:|
| Original live capture | 7 | 0.901 | 1.4700 → 1.5017 | 0 / 8 |
| Original replay capture | 7 | 0.897 | 1.4888 → 1.5179 | 0 / 8 |

The NLL columns show each fold's most agent-like human quartile under that condition. The exact same 9,637 agent-trajectory timestamps also produced held-source AUROC 0.89804 under live capture and 0.89688 under replay capture. This paired comparison controls the trajectory and all image history ages. Native clock matching leaves runtime presentation timing as a residual limitation. The similarity of the two scores constrains how much this capture difference accounts for the measured domain separation. It does not identify all the causes of that separation.

In the replay-matched condition the wide model's Movement loss rose from 1.35179 to 1.38516 and Focus loss fell from 0.13706 to 0.13270. Minimum effective sample size was 23.45% of the unweighted rows. All 32 residual-head fits ran for 350 steps with the same initialization, sampling schedule and optimizer per fold. The complete run took 97.59 s on the RTX 4070. It missed the registered criterion of a ≥3% improvement on at least 6 of 8 held authors. The saved heads are source-held research artifacts. No weighted actor went into original gameplay.

![Held-author loss and paired optical domain classifier](source-held-capture-and-imitation.png)

[Train and split protocol](protocol.json) · [Full measured results](report.json) · [Learner log](run.log) · [Original agent intake manifest](qualified-agent-train.json) · [Previous live-camera study](../th07-covariate-temporal-sft)
