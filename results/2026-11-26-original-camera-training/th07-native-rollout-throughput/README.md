# TH07 native rollout throughput and transport

The signed original action logs establish 82.375 seconds of four-way game overlap on Accelerator and Endeavor. The measured aggregate rate is 202.31 native ticks per second, split 119.78 and 82.53. A second four-way overlap measured 196.25 ticks per second for 23.282 seconds. Two originals running in separate single-game host lanes measured 103.63 ticks per second together. These are active native gameplay intervals, after accounting for the uncertainty in cross-host monotonic clock mapping. Menu time, final game settlement and artifact transfer are outside those intervals.

The six original training tapes used for the first protected update contain 8,601 decisions and 63,666,920 bytes in the recorder's compressed policy traces. The local transport benchmark decoded each candidate and compared every camera byte, sampled action, log-probability, value and clock with the signed source.

| Payload | Bytes | Reduction | Aggregate encode | Aggregate decode |
| --- | ---: | ---: | ---: | ---: |
| Original compressed NPZ | 63,666,920 | — | — | — |
| 64-decision difference blocks with Zstandard level 1 | 55,085,988 | 13.5% | 0.72 s | 0.46 s |
| 64-decision difference blocks with Zstandard level 3 | 54,161,254 | 14.9% | 1.36 s | 0.50 s |
| Lossless H.264 plus decision metadata | 52,765,610 | 17.1% | 1.17 s | 1.64 s |
| FFV1 plus decision metadata | 46,890,235 | 26.3% | 2.14 s | 2.72 s |

The original game runs and samples policy inputs locally on each rollout host, so the LAN carries no camera or action messages on the real-time input path. Signed evidence is transferred in bounded packages after disposition. The codec timings are local CPU costs and exclude network traffic. Actual source transfer still uses the original byte-preserving SSH workflow. The offline compression results support testing FFV1 for cold policy-camera archives where a slower decoder is acceptable.

[Four-way original cohort](../th07-ordinary-contact-fast-read-extension) · [Complete PPO original cohort](../th07-contact-timed-ppo) · [Clock and rate ledger](verified-throughput.json) · [Per-credit codec measurements](rollout-transport-benchmark-video.json)
