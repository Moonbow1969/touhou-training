# TH07 movement and Focus supervised fit

The same eight authenticated Normal Reimu A TRAIN authors provided 20,444 exact Stage 1 camera windows with original movement and Focus labels. Every fold trained on seven authors and evaluated the eighth. A frozen camera encoder supplied the features. The fit used the legacy image and causal four-native-tick difference as the actor input.

| Model scored on held-out TRAIN authors | Macro joint log loss |
|---|---:|
| Frozen six-game PPO parent | 1.589971 |
| Factorized movement and Focus residuals | 1.307459 |
| State-dependent interaction | 1.308178 |
| Interaction fit with Focus labels shuffled within author and 500 native ticks | 1.307938 |
| Constant interaction | 1.308587 |

The factorized supervised fit reduced joint log loss by 17.77% from the frozen parent. The state-dependent model was worse than the factorized model by 0.000720 nats on average and improved four of eight folds. It lost to the shuffled-label control in the macro average by 0.000241 nats. All three interaction arms kept the fitted movement and Focus marginals for every camera input. The experiment's primary gate favored retaining the factorized fit for subsequent shadow diagnostics.

The accompanying report records every fold, proposal likelihood by true action and 500-tick bin, and both offline learning stages. Encoder extraction took 177.7 CPU wall seconds and the complete fit and eight folds took 69.0 CPU wall seconds. The joint fit state stores the factorized weights and each diagnostic interaction. The scores apply to authentic original replay observations, with the original gameplay effect to be measured prospectively.

## Original TRAIN shadow evidence

The standard five-output policy export passed bitwise Shoot, Bomb and value parity on 7,795 exact camera contexts from six authentic Game Starts played by the frozen parent. In the first 2,000 native ticks, probability of movement was 64.22% for the parent and 66.48% for the factorized fit. The corresponding Focus probabilities were 46.68% and 15.44%. From tick 6000 onward, probability of Focus was 69.98% and 51.36% on the 568 available contexts.

Reweighting the nine verified direction interventions at each of ten independent TRAIN states gives the following expected survival probability under those same eight-tick direction interventions. The reference protocol supplies the other keys and all subsequent actions.

| Horizon | Frozen parent | Factorized fit | Factorized minus parent, descriptive 95% |
|---|---:|---:|---:|
| 64 native ticks | 29.21% | 29.42% | +0.22 pp [−4.13, +4.34] |
| 160 native ticks | 27.93% | 27.86% | −0.07 pp [−4.59, +4.20] |

The factorized policy was evaluated offline on the parent camera stream. At the 160-tick horizon, the ten original interventions show no improvement over the parent. The selection decision retained the frozen parent for original gameplay.

[Verified shadow comparison](factorized-motion-focus-shadow.json) · [Actual direction intervention reweighting](branch-direction-reweight.json) · [Standard shadow checkpoint](factorized-motion-focus-shadow.ts)
