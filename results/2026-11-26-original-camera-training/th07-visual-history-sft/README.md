# TH07 visual history SFT

We fit three equal-size 26,255-parameter residual heads on 18,014 exact matched camera/action pairs from eight authenticated human Normal Reimu A replay authors. Each fold holds out one entire author. The most recent input is always the original current camera with its absolute four-tick difference. The context has four tokens. It contains only that current observation, observations at 0/4/8/12 native-tick lags, or observations at 0/4/12/24 lags. All arms train and score the same decision rows.

Initial all-head fitting improved movement and Focus imitation and increased the held Shoot loss. In the matching experiment below, only Movement and Focus could change.

| Mean held-author negative log-likelihood | Current only | 0/4/8/12 | 0/4/12/24 |
| --- | ---: | ---: | ---: |
| Movement | 1.16056 | 1.14951 | 1.14621 |
| Focus | 0.16410 | 0.12475 | 0.11635 |
| Focus at tick 4000 and later | 0.19148 | 0.13862 | 0.12888 |

We independently applied the frozen current-only and widest-history models to 6,510 actual original camera decisions with exact visual histories. Mean action-distribution distances were 11.10% for Movement and 9.66% for Focus. Expected four-tick movement switching on those fixed images moved from 74.0% to 71.9%, and from 70.3% to 67.1% at tick 4000 and later. Shoot, Bomb and critic matched exactly on the tested inputs. These shadow estimates hold the visible trajectories fixed.

The original runtime uses past features derived by the same immutable camera encoder. It keeps the native ages of actual saved observations and substitutes a current feature only when a past image is unavailable. No coordinates, inventory or phase labels enter the policy.

[All-head control and per-author results](unrestricted-head-study/report.json) · [Movement and Focus fit](movement-focus/report.json) · [Same-camera shadow](movement-focus/original-shadow.json) · [Human native Focus reference](movement-focus/human-physical-focus-reference.json)

The first actual original witness used two prospectively registered matched controller seeds. The wider actor advanced 296 and 2,863 extra Stage 1 native ticks. Both arms reached Stage 2 in zero of two credits. Over the matched exposure, switching increased in one pair and decreased in the other. All original inputs were independently tied to the physical key slots, including 4,862 complete four-tick intervals. The wide actor's one visible Letty credit held Focus on 4 of 205 ticks. Over the same first 205 ticks after independently visible Letty, the eight human training references held Focus on 1,105 of 1,640 ticks, or 67.4%.

[Equal-exposure human words](movement-focus/human-matched-letty-205.json) · [Physical original outcomes and source archives](../th07-visual-history-sft-original) · [Matched original camera film](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-wide-vs-current-native-cameras.mp4)
