# TH07 native rollout throughput and transport

The signed original action logs establish 82.375 seconds of four-way game overlap on Accelerator and Endeavor. The measured aggregate rate is 202.31 native ticks per second, split 119.78 and 82.53. A second four-way overlap measured 196.25 ticks per second for 23.282 seconds. Two originals running in separate single-game host lanes measured 103.63 ticks per second together. These are active native gameplay intervals, after accounting for the uncertainty in cross-host monotonic clock mapping. Menu time, final game settlement and artifact transfer are outside those intervals.

The six-way run overlaps three distinct physical-core lanes on each host. Across four signed simultaneous windows totalling 70.435 seconds, we verified 19,956 adjacent original ticks and 4,996 applied policy actions, or **283.32 ticks/s** and **70.93 actions/s**. All 4,972 complete control windows within the overlap consumed exactly four native ticks. One omitted native clock sample was excluded conservatively. The whole 32-original cohort has 47,127 fully exact four-tick windows out of 47,128 complete windows. Cross-cohort throughput is descriptive because the concurrent games and time intervals differ. [Signed six-lane rate ledger](six-lanes/verified-throughput.json) · [Six-lane original timeline](six-lanes/six-lane-timeline.png)

Momentum and Entropy later completed separate same-build original-game qualifications at 59.93 and 55.19 native ticks/s. Both handled every original consumed input in their qualification credits. The measured six-way figure above belongs to Accelerator and Endeavor alone. [Momentum real Normal run](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-momentum-normal-engineering-21771201) · [Entropy real Normal run](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-entropy-normal-engineering-21771301)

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

On 208 comparable active camera decisions from three independently certified same-trajectory live and official playback pairs, the matching native tick produced mean grayscale pixel error of 0.634 on a 0–255 scale. The −1 and +1 tick alternatives yielded 4.287 and 4.434. The same tick was the unique best match for 167 decisions. No tested image pair was byte-identical. Rendering and acquisition differences therefore remain possible inputs to human-versus-agent classifiers. [Per-frame signed comparison](same-trajectory-camera-alignment.json)
