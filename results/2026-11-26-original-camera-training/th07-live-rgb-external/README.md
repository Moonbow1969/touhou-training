# Frozen RGB localization on a new live TH07 original

On one untouched live TH07 Normal credit, RGB at 96×112 reduced the frozen position probe’s radial RMSE from **90.40 to 13.28 native pixels**. Coordinate MAE was **5.63 versus 41.83 pixels**. RGB landed within 12 native pixels on 481/617 measured pairs, with 41/617 for the legacy grayscale probe. Both probes had already been trained on three different complete origins.

![Frozen Reimu localization error in four clock scopes](frozen-external-localization.png)

| Native scope | Paired decisions | 96×112 RGB radial RMSE | 96×112 legacy gray radial RMSE |
|---|---:|---:|---:|
| All eligible Stage 1 | 617 | 13.28 | 90.40 |
| Before tick 2000 | 266 | 7.76 | 103.09 |
| Ticks 2000–3999 | 126 | 18.70 | 78.93 |
| From tick 4000 | 225 | 14.71 | 79.72 |

The sensors took both color and grayscale from the exact same XImage during the original policy-controlled live credit. Among 1,279 physical paired decisions, 1,271 had causal same-tick coordinates and 1,276 had the exact prior `t−4` camera. Requiring both endpoint position readings and a contiguous original controller-active stage gave 1,260 pairs. Stable native state zero, no active Bomb or miss and all four slots of the previous requested input physically consumed reduced the final set to 617. The experiment froze both exported models throughout. Across 320 recorded 192×224 color frames, zero had an exact four-native-tick predecessor at the same resolution. The high-resolution temporal arms have no measurement on this credit.

This one credit ended at Stage 1 tick 5132. The calibrated Letty glyph did not appear, and the qualified camera rows coexist with a known whole-credit control timing failure. The estimate is for camera localization in slices of one live source. Policy performance, later boss phases and generalization across live origins require their own evidence.

[Signed metrics and selection counts](report.json) · [Per-decision predictions](frozen-external-predictions.npz) · [Frozen fits and exported TorchScript](../th07-visual-localization-audit/) · [Original RGB and timing archive](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-game-start-rgb-shadow-21771241)
