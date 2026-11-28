# Two camera resolutions from one original TH07 observation

A private instance of retail Perfect Cherry Blossom 1.00b replayed Talaysen's registered Normal Reimu A training recording. It sampled 256 observations spanning native Stage 1 ticks 4 through 1,136. Every observed tick matched the prior and current human input words and the exact native replay cursor. The two image sizes came from one X11 image request. Both covered the same 384×448 original pixel rectangle at [32, 16, 416, 464). The source replay clock advanced at 59.43 native ticks/s. [Source and measured timings](engineering-proof.json)

| Quantity | Original measurement |
|---|---:|
| Stable observations / available four-tick slots | 256/284 (90.14%) |
| Consecutive four-tick intervals | 227/255 |
| Longest interval between retained observations | 8 ticks |
| Endpoints with 4 consecutive grayscale frames | 181 |
| Endpoints with 4 consecutive grayscale/difference pairs | 164 |
| Two image reductions together, median / p99 | 0.60 / 0.94 ms |
| Combined compression and numeric recording, median / p99 | 3.35 / 30.44 ms |
| Normal sample from X11 request to completed writes, median / p99 | 6.15 / 32.71 ms |
| Stored 96×112 / 192×224 gzip streams | 1.68 / 6.67 MB |

Both image sizes exactly reproduced the corresponding independent Pillow luminance and BOX-resampling result on each of five predetermined color crops. The same 256 native tick positions and human controls apply to both streams. Directly shrinking an already rounded high-resolution image changes some low values by up to 2 grayscale units. Comparing against the previous replay run at the 249 shared ticks, 236 low-resolution frames were byte-identical and 97.93% of pixels matched. These comparisons support pairing both image resolutions from the same live sample. Elapsed times include five sparse color witnesses, whose recording took a median 53.8 ms. [Original source recordings with remote SHA](original-recordings.json)

A 2×2 comparison of resolution and history can use the same 164 eligible endpoints for all four arms. Each endpoint has 5 untouched camera frames separated by exactly 4 ticks. Four grayscale-plus-difference states can be formed from those 5 frames. Frames need only be stored once. At the observed opening-scene compression rate, 24,667 samples would need approximately 162 MB for low resolution and another 642 MB for high resolution. Later-stage compression and timing remain unmeasured.

![Same original crop, independently enlarged low-resolution grayscale and native high-resolution grayscale](last-registered-resolutions.png)

The original cropped color reference is on the left, the 96×112 policy frame is in the center, and its paired 192×224 observation is on the right. No gameplay policy, optimizer or benchmark score was produced. To reproduce the checks, extract this engineering archive and the [original 96×112 training source](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-retail-100b-human-wave2-11-s1-camera-input-xy.zip), then pass both to [the verifier](verify_resolution_capture.py). The [C sensor](retail_dual_sensor.c) builds with the [retail observer include directory](../../../tools/rollout-worker-probe/th07-retail100b/) on the compiler search path.
