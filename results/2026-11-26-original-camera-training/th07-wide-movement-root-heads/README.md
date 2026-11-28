# Isolating the TH07 wide-history Movement head

The candidate keeps the learned wide-history Movement logits and returns the frozen a6e1 Focus, Shoot, Bomb and critic values exactly. The companion returns all of the a6e1 outputs through the same three-input runtime and supplies the same 128-value visual cache token. This allows a paired native test to vary Movement while keeping the action sampler and camera preprocessing under the same implementation.

We checked 6,534 camera decisions from four signed original Normal TRAIN sources, including all 6,510 decision contexts with the three available native lags. Every tested output was bitwise equal to its designated reference at matching batch size. The GPU pass covered both live arithmetic and the earlier offline difference convention. One complete source also passed batch-one CPU replay for all 1,663 original decisions, including 1,657 complete contexts. Another 320 CPU decisions sampled the opening and late segments across all four sources and exercised missing history. The two camera arithmetic conventions differed by up to one float32 rounding step. Both graph branches retain their original pooling reductions while sharing the same convolution.

| Signed Stage 1 camera scope | Decision histories | Frozen wide Focus probability | Original / companion / Movement transplant |
|---|---:|---:|---:|
| Whole scope | 6,510 | 22.59% | 49.53% |
| Before tick 2000 | 1,972 | 13.06% | 46.25% |
| Ticks 2000 to 3999 | 2,000 | 23.81% | 50.73% |
| From tick 4000 | 2,538 | 29.02% | 51.15% |
| First 384 ticks after verified Letty glyph | 260 | 80.68% | 91.95% |

These Focus rates are expected probabilities on each fixed frame sequence. The preceding two paired original credits compared policies with learned changes in both Movement and Focus. Wide gained +296 and +2,863 Stage 1 ticks in those pairs, with no Stage 2 arrival in any arm. That comparison is a two-pair exploratory witness and does not estimate a Movement-only effect.

| Warm batch-one CPU regime | Forward p50 / p95 | Cache and forward p50 / p95 |
|---|---:|---:|
| Frozen a6e1 standalone | 7.67 / 7.99 ms | 7.79 / 8.12 ms |
| Frozen wide standalone | 15.86 / 16.71 ms | 15.97 / 16.86 ms |
| a6e1 with the paired cache ABI | 8.10 / 8.38 ms | 8.34 / 8.65 ms |
| Wide Movement with root outputs | 8.36 / 8.66 ms | 8.55 / 8.88 ms |

Timing covers 120 warmed decisions per measurement on the local machine with one Torch CPU thread. Graphics capture, native transport, sampling and key application have their own costs. The model accepts a normalized `float32[N,2,112,96]` current image and absolute difference, `float32[N,3,128]` cached embeddings, and `bool[N,3]` availability. The history ages are exactly 4, 12 and 24 native ticks. The shared runtime uses zero difference when the immediately preceding frame is unavailable at `t−4`, and marks unavailable older tokens explicitly. Native clock fields order observations. Policy inputs contain only cameras and camera-derived features.

A separate real timing-excluded capture had two successive gaps at native ticks 3572 and 3580. Both exports used zero difference and shared the exact available older tokens. The hypothetical shortcut of subtracting the last image across each gap would change 9,157 and 9,327 pixels, and the root Focus probabilities would change from 72.34% to 38.82% and from 1.05% to 52.93%. The 16-frame runtime check stays outside the primary 6,510 contexts. [Signed physical gap check](native-gap-proof.json)

The subsequent full sequential CPU audit matched all 6,534 real rolling-cache rows bitwise. The 600-decision repeat measured cache-inclusive p95 of 9.51 ms for a6e1, 19.46 ms for old wide, and 10.31 ms for the transplant. These are separate local timings taken during the longer validation. [Full CPU report](full-cpu-report.json) · [Full CPU audit log](full-cpu-audit.log)

The companion also passed an independent full CPU batch audit in both camera arithmetic conventions, plus 512 batch-one opening and late stream decisions. Each of the 6,534 camera rows changed at least one Movement logit between the two exports. The four other outputs and token stayed bitwise equal. In its 600-decision repeat, cache-inclusive p95 was 9.17 ms for the companion and 9.01 ms for the transplant. [Matched companion CPU report](paired-cpu-report.json) · [Matched companion log](paired-cpu-audit.log)

## Momentum and Entropy deployment path

Both hosts previously ran the same signed Python packet driver under an isolated original TH07 installation. Offline generation from that byte-identical source produced a single compiled driver SHA `e86cad22b95291547ccfcfd7557f05aeb647b8b54ab25e9981fa74d447bf9a13`. Both arms load through this exact driver and the original `visual_history.py`. The patch leaves the 32-byte native packet, one-thread Torch setup, four stochastic category draws, mask mapping, original controller writer and passive contact observer intact. The C binaries and original game assets stay at their registered digests.

Before a prospective physical round, each isolated host canary should load both policy artifacts with its own frozen Torch build, verify the history slots and returned token on the same taped fixture, then seal newly registered ordinary Game Start slots with native input-window receipts. The locally measured latency does not certify either host's end-to-end capture. The offline study launched zero native games.

[Candidate TorchScript](wide-movement-root-heads.ts) · [a6e1 companion](a6e1-same-cache.ts) · [Full original-bank proof](bank-report.json) · [Offline gate and full CPU source](offline-gate.json) · [Local host-driver build](native/native-worker-build.json) · [Previous physical pairs](../th07-visual-history-sft-original/) · [Two-host original native custody](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-rgb96-two-host-eight-originals-21771251-21771354)
