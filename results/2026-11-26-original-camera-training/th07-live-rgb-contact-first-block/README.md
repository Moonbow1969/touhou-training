# Live TH07 contact forecast on five original credits

The first scheduled block compares RGB96, matching legacy grayscale and a fitted constant across five held-original folds. RGB reduced the mean forecast NLL relative to grayscale, with source-paired uncertainty spanning zero at both horizons. Grayscale ranked contacts better at H32 and H64. The color-based localization improvement seen in the same capture system did not carry over to a clear practical contact forecast advantage.

| Horizon | Input | NLL ↓ | Brier ↓ | AUROC ↑ | Average precision ↑ |
|---|---|---:|---:|---:|---:|
| H32 | Fitted constant | **0.11697** | **0.02417** | 0.5000 | 0.02473 |
| H32 | Legacy gray | 0.12034 | 0.02448 | **0.7104** | 0.07631 |
| H32 | RGB96 | 0.11866 | 0.02439 | 0.6959 | 0.07639 |
| H64 | Fitted constant | 0.23419 | 0.05814 | 0.5000 | 0.06162 |
| H64 | Legacy gray | 0.23081 | 0.05856 | **0.7655** | **0.22149** |
| H64 | RGB96 | **0.22486** | **0.05786** | 0.7429 | 0.19022 |

![Per-original contact forecast accuracy and ranking](risk-by-held-original.png)

The inputs use 3,663 matched live Normal decision clocks across strict original 21771242 and the first two fixed slots on each of Momentum and Entropy. Those decisions contain 10 distinct measurable native contact events for H32 and 15 for H64. Fit only to the remaining four sources in each fold. The two RGB and gray networks share the same 25,370-parameter architecture and training updates. Source 21771241 stays external engineering evidence and contributes zero optimizer rows. The source roster binds each physical decision tape, original role and evidence needed to reconstruct the exact RGB/gray clocks, current actionable state and complete future labels.

The RGB−gray paired 95% bootstrap intervals are −0.02745 to −0.00338 for H32 AUROC and −0.04131 to −0.00398 for H64. At a fixed 0.20 threshold, RGB matched zero of 10 H32 events with zero of 3,583 background decisions flagged. At H64 it matched one of 15 events and flagged 38 of 3,464 background decisions. The five-origin intervals are descriptive. This is the fixed initial block. Its estimates remain available independent of the separately scheduled complete eight-slot source analysis. The forecast did not control any native game.

[Original source and role roster](roster.json) · [Fold results](report.json) · [Fixed-threshold counts](fixed-thresholds-pooled.json) · [Actual optimizer log](train.log) · [Two-source engineering result](../th07-live-rgb-contact-engineering/) · [External localization result](../th07-live-rgb-external/)
