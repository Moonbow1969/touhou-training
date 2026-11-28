# TH07 sprite localization and four-tick control prediction

On 14 held-out original TRAIN credits, current-position radial RMSE was **68.37 native pixels** for the frozen visual representation and **101.84 pixels** for the bounded spatial heatmap. The frozen representation performed better on all 14 credits and still left a large localization error. Four-tick displacement was much easier when the supplied input included the actually consumed direction and Focus. An empirical action-only model matched or beat the visual dynamics models in the aggregate.

![Held-original sprite position error and movement prediction](navigation-auxiliary.png)

| Current position error | Valid decisions | Original credits | Frozen coordinate MAE / radial RMSE | Spatial coordinate MAE / radial RMSE |
| --- | ---: | ---: | ---: | ---: |
| Whole Stage 1 | 11,054 | 14 | 32.31 / 68.37 px | 50.73 / 101.84 px |
| Native tick 4,000 and later | 4,988 | 12 | 38.47 / 79.28 px | 62.88 / 121.22 px |
| First 384 ticks from independently verified Letty glyph | 585 | 7 | 35.57 / 65.33 px | 52.93 / 108.66 px |

| Four-tick displacement radial RMSE | Whole Stage 1 | Tick 4,000+ | Verified Letty |
| --- | ---: | ---: | ---: |
| Zero motion | 6.91 px | 6.24 px | 3.79 px |
| Carry observed previous native motion | 7.18 px | 6.66 px | 4.03 px |
| Empirical consumed direction and Focus only | 2.43 px | 2.47 px | 1.71 px |
| Frozen visual features | 6.01 px | 5.57 px | 3.57 px |
| Frozen visual features and consumed action | 2.59 px | 2.61 px | 1.85 px |
| Spatial visual features | 6.90 px | 6.25 px | 3.81 px |
| Spatial visual features and consumed action | 2.45 px | 2.54 px | 1.76 px |
| Spatial visual features and permuted held action | 9.55 px | 8.95 px | 7.34 px |

Adding actions improved four-tick displacement predictions on each of the 14 originals for both architectures. The paired mean frozen-feature improvement was 3.43 px with a descriptive whole-credit bootstrap interval of 3.15–3.70 px. The spatial improvement was 4.46 px with interval 4.09–4.84 px. The spatial action model minus the empirical action-only baseline was +0.012 px overall, with paired interval −0.002 to +0.026 px. In the late part of the stage the empirical action-only model had lower errors on all 12 measured originals. This result measures the deterministic controller's local displacement only. The model has no enemy, projectile, collision-risk or full-game dynamics target.

## Original evidence and split

The 14 independent training sources are the same signed ordinary Normal Reimu A originals from the [current-contact study](../th07-current-contact-g1/). Each originally used the unchanged legacy-camera actor. The causal observation is the current frame and the absolute difference from its exact four-tick predecessor. Raw native x/y appears only in offline targets and in the explicitly labeled native-motion reference baseline. Action-conditioned predictions use direction and Focus in the signed original word the game actually consumed.

The four test folds partition entire credits. A training example needs a coherent Stage 1 clock, native controllable state 0 throughout the past and future four-tick span, unchanged miss count, and a pure consumed command on all four next slots. Respawn, active Bomb and unknown intervals remain outside this experiment. From 21,542 recorded original actor decisions, 11,054 met every camera and label gate. The per-source receipts enumerate failed conditions, the late counts and original camera hashes. All scope aggregations weight original credits equally. Bootstrap intervals resample credits and describe this cohort.

The spatial head learns a 24 by 28 heatmap. Both displacement heads use their own regressors of the same size inside each backbone. The fitted model sees no stage clock, native coordinates, player memory, or Letty annotation. The phase check uses an independently calibrated visible glyph solely for reporting.

## Reproduce

Use `scripts.fit_th07_navigation_auxiliary` with the verified G1 reports and their five original raw-source studies from the above ledger, the [calibrated original glyph](../th07-normal-letty-entry-audit/), and the [frozen parent](../chained-six-game-ppo/policy/policy.ts). The script verifies exact raw custody and camera-native alignment before the split. Use `--device cuda`. This bounded run took 35.0 seconds including intake, 180 updates per fold and model, assessment and the final diagnostic fit on the local RTX 4070.

[Per-credit metrics and optimizer history](report.json) · [Frozen protocol](protocol.json) · [Training log](training.log) · [Offline checkpoint](navigation-auxiliary.pt)
