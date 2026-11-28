# TH07 contact risk on six original Normal credits

Six frozen-parent TRAIN credits supplied 4,490 signed camera contexts with both future-contact horizons and 18 individually witnessed physical contacts. The combined clock, stock and camera readout lowered source-macro 64-tick NLL from **0.24443 to 0.22443** relative to the intercept and improved four of six source folds. Its 32-tick NLL improved in three of six folds. Its 32-tick Brier score rose from 0.02636 to 0.02702.

| Inputs | 32-tick NLL | 64-tick NLL | 32-tick Brier | 64-tick Brier |
| --- | ---: | ---: | ---: | ---: |
| Intercept | 0.12533 | 0.24443 | 0.02636 | 0.06148 |
| Native clock and stock | 0.12569 | 0.24573 | 0.02638 | 0.06198 |
| Frozen camera features | 0.12006 | 0.22545 | 0.02711 | 0.06140 |
| Native clock, stock and camera | 0.11987 | 0.22443 | 0.02702 | 0.06106 |

Each fold trained on the other five original credits with equal source weights. There were 94 positive camera labels at 32 ticks and 229 at 64 ticks. These are horizon labels from overlapping input windows around the 18 events. Across both source waves 49 of 4,539 potential camera contexts lacked complete labels at both horizons and stayed outside the fit. A fitted camera head predicts contact under the recorded parent's subsequent actions. It does not establish the effect of choosing another action. The diagnostic ran in 38.0 CPU wall seconds and did not control the game.

The [two-source pilot](../th07-direct-contact-risk-pilot/) and six-source fit use the same code and ridge penalty. The newer fit includes the two original pilot credits. The cohorts in [experiment history](experiment-history.json) overlap.

## Reproduce

The [frozen parent](../chained-six-game-ppo/policy/policy.ts) has SHA-256 beginning `a6e1dec1`. Assemble the published original archives under their two study folders and retain each study's signed summary and label CSVs. [Verified release assets](../th07-ordinary-contact-expansion/release-assets.json)

```powershell
$results = 'results/2026-11-26-original-camera-training'
python -m scripts.fit_th07_direct_contact_risk "$results/chained-six-game-ppo/policy/policy.ts" $newResult --bank $pilotSources c7f5f24a8a09a552db426f20e5d2effc57a6a2d580ee8e7eddfaae567b4db618 --bank $expandedSources 722be4ea2ce4cb65157e5e03f3c82d4d5a08eb89f6ca03c4312994faeb98b8c7
```

[Frozen protocol](protocol.json) · [Per-source loss, Brier and optimization history](fit.json) · [Training log](training.log) · [Diagnostic head checkpoint](contact-risk-fit.pt)
