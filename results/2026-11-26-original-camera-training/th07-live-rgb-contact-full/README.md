# Live TH07 contact forecast across eight original credits

RGB96 added a modest camera-only contact ranking signal on the complete collection. It raised mean AUROC from **0.6208 to 0.6498** at H32 and **0.6694 to 0.6950** at H64. The first five-source block had favored grayscale at both horizons, so the result remains sensitive to the source cohort. The fixed thresholds delivered few true contacts at low false-positive rates, and the forecast stayed offline.

| Horizon | Input | NLL ↓ | Brier ↓ | AUROC ↑ | Average precision ↑ |
|---|---|---:|---:|---:|---:|
| H32 | Fitted constant | **0.11801** | **0.02453** | 0.5000 | 0.02513 |
| H32 | Legacy gray | 0.12055 | 0.02496 | 0.6208 | 0.05190 |
| H32 | RGB96 | 0.11822 | 0.02460 | **0.6498** | **0.06606** |
| H64 | Fitted constant | 0.23430 | 0.05842 | 0.5000 | 0.06209 |
| H64 | Legacy gray | 0.23657 | 0.05978 | 0.6694 | 0.15139 |
| H64 | RGB96 | **0.23095** | **0.05823** | **0.6950** | **0.15298** |

![Eight held-original contact risk folds](risk-by-held-original.png)

The source schedule closed all eight original slots. Seven passed the prospectively registered native control and color checks, and they joined the previously qualified original 21771242. Original 21771254 is a physical Game Over and a technical exclusion after a 200.571 ms observer maximum exceeded the 100 ms gate. Original 21771241 remains a previously scored external engineering diagnostic outside all gradients and reported fold means. Every score in the table comes from a model that leaves out the entire test source. The actor used to generate all games stayed fixed. The previously published two-source and five-origin experiments retain their original dispositions.

The matched cohort contains 6,135 decisions and 16/24 distinct measured contact events at H32/H64. Both camera models used the same 25,370-parameter architecture, 180 updates per fold, same-source current plus `t−4` difference, and identical physically witnessed outcomes. Native state, chronology and consumed words define and validate the labels. The network receives pixels. Both horizons require the full observed 64-tick future, so windows cut off by an original terminal remain outside the measured denominator.

The paired 95% origin bootstrap interval for RGB−gray AUROC is +0.00033 to +0.06260 at H32 and −0.00622 to +0.07447 at H64. The intervals for NLL and average precision include zero at both horizons. At a fixed score of 0.20, RGB hit 0/16 H32 events with zero of 6,007 background decisions flagged, and 1/24 H64 events with 116 of 5,819 background decisions flagged. At 0.10, H64 hit 5/24 events and flagged 391 of 5,819 background decisions. These measurements predict contact under the realized behavior of these early originals. They leave action selection, late boss performance and stage clear rates open.

[Frozen original role roster](roster.json) · [Full fit report and per-source intervals](report.json) · [Fixed-score event and background counts](fixed-thresholds-pooled.json) · [Original timing exclusion](excluded-21771254-admission.json) · [Optimizer log](train.log) · [Five-source block](../th07-live-rgb-contact-first-block/)

[Eight scheduled native source archives](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-rgb96-two-host-eight-originals-21771251-21771354) · [First qualified source 21771242](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-game-start-rgb96-21771242)
