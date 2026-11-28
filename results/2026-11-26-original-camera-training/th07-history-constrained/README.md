# TH07 own-history movement calibration

The experiment fits action-history calibration on contiguous native human decisions. It compares the scalar hold head and the asymmetric dwell head with the same replay clips, optimizer updates, author partitions, and constraints. Each fold uses seven authenticated TRAIN replay authors and scores the eighth. The project's held-out gameplay pool remains outside the experiment.

Each clip has 48 original four-tick decisions. The distribution of previous direction and elapsed dwell starts from the signed replay history and propagates through the policy's own categorical decisions. The first eight decisions are burn-in. The camera and all nonmovement outputs remain frozen. Game clocks locate analysis intervals and supply no policy feature.

The objective retains teacher-forced likelihood and adds learned nonnegative dual weights for the rollout constraints. The two rate targets are native direction-switch and neutral occupancy within 3 percentage points. The neutral-run tail target is at most 10% remaining neutral at 1.3 times the training authors' native 90th-percentile run duration, rounded up to a complete decision. Only new runs with enough subsequent observed decisions enter this comparison. Moving run duration is assessed at nine registered CDF points and by median, with a one-decision median tolerance. The NLL preservation tolerance is 0.02 nats.

The gradient proof uses two original signed clips. Deterministically supplying their original replay words gives the exact same duration, switch, and occupancy counts as the independent label computation. The learned forward recursion conserved probability mass to 4.18×10⁻⁷ and gave nonzero derivatives for all three tested quantities.

[Starting heads and comparison](../th07-asymmetric-dwell/README.md) · [Exact original camera measurements](../th07-factorized-dwell/README.md)
