# Live TH07 RGB contact forecast, two-source engineering test

Color improved ranking over grayscale for this held original. Both learned models had worse probability calibration than the fitted constant baseline. The RGB H32 model flagged 74 of 603 background decisions at a probability of 0.20 while recovering one of the two measurable contacts. The H64 model flagged 192 of 580 background decisions and two of the three contacts at the same threshold.

| Physical horizon | Frozen approach | NLL ↓ | Brier ↓ | AUROC ↑ | Average precision ↑ |
|---|---|---:|---:|---:|---:|
| 32 original ticks | Fitted constant | **0.12369** | **0.02544** | 0.5000 | 0.0258 |
| 32 original ticks | 96×112 legacy gray | 0.16980 | 0.03624 | 0.6202 | 0.2196 |
| 32 original ticks | 96×112 RGB | 0.15522 | 0.03114 | **0.6516** | **0.3617** |
| 64 original ticks | Fitted constant | **0.24497** | **0.06062** | 0.5000 | 0.0630 |
| 64 original ticks | 96×112 legacy gray | 0.37791 | 0.11308 | 0.6316 | 0.1556 |
| 64 original ticks | 96×112 RGB | 0.37090 | 0.10873 | **0.6351** | **0.2035** |

The GPU fit used only the technically qualified TH07 Normal original 21771242. It included 393 physically actionable decisions with 16/40 positive labels at H32/H64. Frozen models were evaluated on 619 decisions from independently initialized 21771241, with 16/39 positive labels. Its whole-credit input timing was technically excluded from training. Each admitted row still had an independently verified actual current and four-tick-earlier camera and an intact 64-tick future native record. Unknown, already-hit and Bomb-active starting states are outside this risk set. A positive requires the native `0→2` player-state transition and the original collision event bit, under the actual realized behavior. Current and prior grayscale and RGB each come from a shared original framebuffer image. Both models use the same 25,370 weights, optimizer settings and target clocks. Each got 180 AdamW updates. Loading, verification and fitting finished in 6.42 seconds on the RTX 4070.

The independent event counts are two and three in the test original at H32 and H64. They carry more information about generalization than the count of closely spaced decisions suggests. This run only measures how much the matched cameras reveal about the already realized future. No game input or future case selection used the prediction.

[Frozen two-source role manifest](roster.json) · [Outcome report and fixed thresholds](report.json) · [Actual model log](train.log) · [Original diagnostic source](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-game-start-rgb-shadow-21771241)
