# Relative RGB direction values for native TH07 branches

The development model uses one causal 96×112 RGB playfield image and scores all nine Move categories with a shared readout. A small convolutional network predicts a soft player position on a spatial lattice. Shared learned attention reads visual features relative to that position for each Move category. The 12,014-parameter model learns from original survival endpoints. Verified native coordinates can supervise the position head during fit. The model sees only pixels and the candidate action identity when generating its nine estimates.

## Native evidence and support

The predeclared target is restricted survival through 160 native ticks on a branch that initially applies one Move category for 16 ticks and then follows the frozen a6e1 controller. Bomb is disabled only on these training branches. Each confirmed anchor has a common original state and two verified common random trajectories across all nine intervention arms. The free-parent baseline is stored as an additional arm. The independent native verifier qualifies the prior state, camera provenance, native controls, exact 16-tick treatment, continued actor, endpoint and RNG identities. The fitting script consumes its digest-bound admission and computes two-RNG, nine-action support from audited validity flags. It excludes incomplete anchors and keeps separately signed exclusions observable.

| Immutable NPZ field | Type and axes |
|---|---|
| `rgb` | `uint8[A,3,112,96]` from the single matched original camera |
| `root_move_logits` | `float32[A,9]` from the original calibrated a6e1 grayscale input |
| `credit_id`, `anchor_tick` | `int64[A]` |
| `native_arrival_xy` | `float32[A,2]`, playfield coordinates in original pixels |
| `survival_ticks`, `first_contact_lead` | `int16[A,10,2]` with the same original arm and RNG order |
| `valid` | `bool[A,10,2]` from independent native proofs |

The initial JSON handoff `th07-verified-h160-direction-anchors-v1` identifies TRAIN role, original actor SHA, NPZ SHA, two-RNG scope, 16/160 tick semantics, training-only Bomb treatment and `[baseline,0,1,2,3,4,5,6,7,8]` arm order. Each anchor row carries credit, original clock, independently observed phase or `unknown`, raw-verifier receipt SHA and native qualification. An earlier short-horizon intervention uses different semantics and remains outside this learner.

The quality report preserves every arm and RNG cell with its raw native numbers, verified status, short-horizon contact flag and any exclusion. A verified contact must have the same lead and contact-free endpoint from 1 to 160. Right-censoring requires a complete 160-tick window and contact sentinel −1. An anchor whose nine mean endpoints tie contributes 0.2 direction calibration weight. Directions with a contact in one RNG stream and censoring in the other, or contact by tick 4, retain their measured endpoints and leave the strong-ranking contrast. The report tracks earliest unavoidable contact across all nine directions in each individual stream, along with the availability of complete strong anchors. A quality-only run produces this report from the immutable archive without fitting.

## Whole-original scoring

Each fold leaves out every anchor from a whole original credit, including both random branches. Fitting weights independent TRAIN credits equally. A phase × direction prior estimates the same centered direction targets on that fold’s permitted TRAIN credits and falls back to a global direction prior when the actual phase lacks training support. The phase is used only by this offline comparator.

Both fitted value vectors subtract their action mean and divide each element by the same within-anchor standard deviation with a fixed floor of 0.08 in normalized survival units. The diagnostic adds 0.25 times this standardized vector to the frozen root Move logits. Each evaluated action has genuine two-branch support. The value difference is the exact empirical weighted sum of the nine restricted survival endpoints under the two Move mixtures. Summaries record common-RNG contrasts, full-support denominators, direction rank agreement, held pose error, KL and paired bootstrap intervals by credit. The free original parent branch is reported separately because it can change direction before tick 16.

The supported-mixture estimand stops at the experimental treatment and continuation. Focus, Shoot, Bomb and critic pass through the frozen actor unchanged in the offline root-output adapter.

## Verified fixture status

Sixteen signed original RGB frames from credit 21771242 passed eager/TorchScript parity, shape, finite-output and unchanged-root-head checks. No original direction labels or optimizer updates were involved. A signed native intervention cohort is needed before the fit can start.

The optional `--pose-initializer` takes its exact SHA through `--pose-initializer-sha256`. It accepts the `visual` and `pose` submodule weights from a separately verified credit split. The loader checks both pose-training and pose-validation origins against the route source IDs and all eight prospective route credits. The checkpoint leaves the direction embedding, attention, relative context and scoring weights at their normal fold-seeded initialization. The actual pretrained checkpoint passed those checks on the same 16 original cameras. The fixture explicitly rejected one known shared validation origin and recorded zero direction-head updates.

[Original image fixture](fixture.json) · [Actual pose initializer compatibility fixture](pose-initializer-fixture.json) · [Verified original camera source](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-game-start-rgb96-21771242)
