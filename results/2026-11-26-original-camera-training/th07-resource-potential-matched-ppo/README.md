# TH07 Normal original pickup reward comparison

Five of six registered TRAIN credits supplied 8,040 verified original movement decisions. All five used the original Japanese TH07 v1.00b Normal Game Start, Reimu A, two starting spares and three Bombs, with zero Continue. The sixth credit missed the whole-source exact-control requirement and did not enter either fit.

Both arms used the same original camera observations and native actions, actor initialization, batches and optimizer. The second fit added the duration-aware potential `0.25 * min(points / next_extend, 1) + 0.15 * Power / 128`. That potential was zero at the authentic terminal. Both fits used the same progress and spare-life terms and applied no fixed Bomb-spend penalty. Point and Power observations came from the suspended original clock and entered reward construction only.

| Measurement | Result |
| --- | ---: |
| Original decisions | 8,040 |
| Advantage correlation between arms | 0.97726 |
| Advantage sign disagreement | 6.2935% |
| Initial matched movement gradient cosine | 0.95811 |
| Initial matched hold gradient cosine | 0.97129 |
| Final same-camera policy KL between fits | 0.0001053 |
| Correlation to the unshaped Monte Carlo advantage, progress and pickup | 0.58771 and 0.56648 |
| Final movement KL from frozen parent, progress and pickup | 0.0010001 and 0.0009560 |

Both gradient cosines and the advantage correlation passed the prespecified near-cancellation thresholds. These results cover this potential, this critic and this batch. They give no measurement of the effect of a different pickup objective on an original clear. We saved both checkpoints and moved the next original comparisons to phase-balanced training.

[Original source archive and collection evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-normal-item-potential-matched-train-originals.zip). Size 117,466,542 bytes. SHA-256 `2ce2892e3c725a1d1bca5bfa7490b83b1f71a9b5f1d463d98b517094a237b3e3`.
