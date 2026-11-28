# TH07 relative movement value on the first two verified originals

The first held-original fit reduced expected contact-free time by **8.54 native ticks** at H160 compared with the same parent probabilities under the fixed 16-tick initial Move treatment. The point estimate at H64 was **−0.11 ticks**. Both training folds use one complete original and hold out the other. Both anchors are at original tick 2200, so the planned cross-clock evaluations require more data.

| Held original | Actual free parent | Parent forced mixture | Learned forced mixture | Best measured fixed direction |
|---|---:|---:|---:|---:|
| 21772121 | 160.00 | 133.93 | 127.86 | 160.00 |
| 21772125 | 117.50 | 139.38 | 128.38 | 160.00 |

![Actual free outcomes compared with supported forced movement mixtures](measured-vs-forced.png)

Each cell in this table is an H160 mean over the two paired physical RNG streams. The learned mixture changes the same-tick Move probabilities and uses exactly the measured 16-tick interventions. Actual free parent can resample its move in that interval. Against that observed reference, the learned mixture measured **−32.14 ticks** at 21772121 and **+10.88** at 21772125. The best fixed-direction oracle is picked after observing both streams and gives empirical gaps of **0 and +42.5** ticks. The experiment measures a fixed conditional intervention with new Bombs disabled in its physical branches.

The two original archives contributed 36 admitted directional stream endpoints and four measured free endpoints. Twelve directional branches contacted obstacles within H160. Two anchors had contact/censor discrepancies by direction between RNG streams. The branch ledger retains those values and separately marks weak ranking evidence. The remaining strong comparison covers 23 untied direction pairs across independent credits. Mean strong concordance was 0.0833 for the visual learner and 0.1333 for the phase prior. The exact-clock and pretrained horizontal-bin priors yielded the same estimates as the phase prior in the one-credit training folds. Native pose error on the two held images was 6.98 and 81.88 pixels. The 1,000 conditional direction permutations preserve both RNG outcomes for each relabeled arm. The one-sided H160 value test for a positive visual gain against the same-intervention parent gave 0.999, and the strong-rank comparison against the phase prior gave 0.761. These are two-credit exploratory diagnostics.

All original Move logits come from a static CPU re-forward in the matching archived host runtime, tied to source gray/prior bytes and both real serialized RNG states. For credit 21772121, local Torch 2.5.1 and native Torch 2.15.0 begin from identical stream state bytes and produce different multinomial Move draws. Matching-runtime logits drive the calculation. The four other allocated originals accounted for in this snapshot retain their physical dispositions, including incomplete branch data, without training rows. The compact artifact binds the original case and independent proof digests.

The model loaded the independently qualified RGB pose initializer and ran 180 optimizer steps per training fold. Both fits and prespecified comparisons completed on the RTX 4070 in 6.16 seconds. This report precedes the whole eight-credit research gate and launched zero original policy evaluations.

[Physical intake and arm/RNG outcomes](native-quality.json) · [Digest-bound input manifest](admission.json) · [Compact measured anchors](native-anchors.npz) · [Fit and held diagnostics](report.json) · [Optimizer log](train.log) · [Design](../th07-relative-move-advantage-design/)
