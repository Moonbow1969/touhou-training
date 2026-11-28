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
