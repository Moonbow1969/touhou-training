# TH07 own-history movement calibration

The constrained asymmetric head cut the average Stage 1 over-switching bias from **+9.04 to +4.40 percentage points** on held-out authors' original camera sequences. Opening bias fell from **+13.29 to +5.45 points**. Both exceeded the 3-point tolerance. The verified Letty segment met the switch tolerance, while neutral occupancy was 5.41 points too low. No phase met all criteria and this run produced no live deployment.

![Switch, neutral occupancy, and tail calibration](diagnostic.png)

| Phase | Exact clips | Asymmetric switch bias, before → after | Asymmetric neutral bias, before → after | Matched scalar switch bias after | Matched scalar neutral bias after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole Stage 1 | 332 | +9.04 → +4.40 pp | +0.22 → +2.27 pp | +5.24 pp | +4.79 pp |
| Opening before tick 2000 | 62 | +13.29 → +5.45 pp | −2.35 → −0.83 pp | +4.40 pp | +5.32 pp |
| First 384 native ticks from verified Letty | 12 | +3.38 → +1.18 pp | −7.96 → −5.41 pp | +2.10 pp | +0.13 pp |

Whole-stage teacher NLL was 0.9131 before and 0.9232 after, within the 0.02 preservation tolerance. Neutral tail survival was 6.34%, below the 10% bound. Average absolute moving-median error fell from 4 to 1 native tick. Mean maximum moving-duration CDF error fell from 0.213 to 0.157 and remained above the 0.10 tolerance. Absolute neutral occupancy error averaged over authors was 7.11 points, even though the signed average bias was 2.27 points. This distinction matters when errors have opposite signs across authors.

Both 3-point rate tolerances were satisfied together for zero of eight authors over the whole stage, one of eight in the opening, and zero of eight on the visible Letty clips.

## Original parent camera shadow

On 2,970 opening pairs from six previously recorded Normal credits, the asymmetric head switched on 42.08% of draws before the rollout objective and 35.08% after it. Neutral share moved from 36.81% to 39.60%. The eight human authors' previously observed reference was 22.83% switch and 34.53% neutral. The original policy camera context and human context can differ.

The highest-progress original credit reached native tick 8271. Its verified Letty glyph starts at tick 6048. Over that original's 95 aligned pairs, the constrained head reduced sampled switching from 32.11% to 27.37% and changed neutral share from 41.32% to 50.40%. The 739 aligned human replay pairs had 20.16% switch and 72.40% neutral.

## Measurement

The experiment fits action-history calibration on contiguous native human decisions. It compares the scalar hold head and the asymmetric dwell head with the same replay clips, optimizer updates, author partitions, and constraints. Each fold uses seven authenticated TRAIN replay authors and scores the eighth. The project's held-out gameplay pool remains outside the experiment.

Each clip has 48 original four-tick decisions. The distribution of previous direction and elapsed dwell starts from the signed replay history and propagates through the policy's own categorical decisions. The first eight decisions are burn-in. The camera and all nonmovement outputs remain frozen. Game clocks locate analysis intervals and supply no policy feature.

The objective retains teacher-forced likelihood and adds learned nonnegative dual weights for the rollout constraints. The two rate targets are native direction-switch and neutral occupancy within 3 percentage points. The neutral-run tail target is at most 10% remaining neutral at 1.3 times the training authors' native 90th-percentile run duration, rounded up to a complete decision. Only new runs with enough subsequent observed decisions enter this comparison. Moving run duration is assessed at nine registered CDF points and by median, with a one-decision median tolerance. The NLL preservation tolerance is 0.02 nats.

The gradient proof uses two original signed clips. Deterministically supplying their original replay words gives the exact same duration, switch, and occupancy counts as the independent label computation. The learned forward recursion conserved probability mass to 4.18×10⁻⁷ and gave nonzero derivatives for all three tested quantities.

The same signed source and feature cache preparation applies as in the [preceding asymmetric dwell study](../th07-asymmetric-dwell/README.md). Use its CLI arguments with `scripts.train_th07_history_constrained --device cuda` to reproduce this experiment.

[Frozen protocol](protocol.json) · [Gradient proof](gradient-probe.json) · [Per-author and original-shadow report](report.json) · [Training log](training.log) · [Offline checkpoint](policy-shadow.ts) · [Exact original camera measurements](../th07-factorized-dwell/README.md)
