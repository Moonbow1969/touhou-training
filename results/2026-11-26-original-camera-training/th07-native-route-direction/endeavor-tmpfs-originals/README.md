# Original TH07 snapshot timing on Endeavor

One TH07 1.00b Normal Reimu A opening reached tick 2368 with one spare life and two Bombs. QEMU saved that live game in **0.870 s**. Five actual restores took **0.647 s median** (range 0.613–1.152 s). Earlier Endeavor disk-backed original games had a median of 10.957 s over 42 restores. The original games differed between cohorts. A [separate matched guest comparison](../endeavor-initial/) measured the storage effect using identical memory contents.

## Two physical starts

| Engineering seed | Original evidence | Fixed technical result |
|---|---|---|
| 21772152 | 472 original actions had native key consumption. The last delivered camera was at tick 1888 and the clock reached 1896. | A menu-phase PID marker became hidden by the live capture mount. The bridge stopped before saving a snapshot. |
| 21772154 | The same original PID was verified before and after the mount replacement. The original input and event buffer preserved the earlier missed decision clock 1136. The first eligible anchor was tick 2368. | Four of five suffixes met the registered full-state gate. The earlier missed decision remains a prefix timing failure. |

All 183 suffix actions reproduced the sampled four-head output and each requested key reached the original. The rightward intervention reached a native contact after 89 ticks. The free, fixed-tape, upward and leftward suffixes reached the 160-tick observation limit without a native contact. The free and fixed-tape runs matched on all 23 observed state fields at all 161 clocks and on the complete native input and event tape. Their gray and RGB cameras matched at 38 of 41 sampled times.

The upward suffix lacked a passive position and state observation at tick 2461. Original game memory recorded the four physical words 145,145,145,145 for the command issued at tick 2460. The subsequent live observation at tick 2462 independently reported previous word 145. The registered native contact bit stayed clear over the entire suffix and the final camera and stock were recorded at tick 2528. The exact position and instantaneous state at tick 2461 remain unknown. Both engineering games contribute zero scientific rows.

The [download manifest](release.json) records the sizes and SHA-256 digests of the original camera, control, input and timing archives. The [original result](21772154-physical-result.json) preserves the fixed gate. The [independent missing-observation audit](21772154-missing-observation.json) checks all CRC-sealed input and acknowledgment records against their two original CSV streams, verifies every requested 4-tick word interval, and compares the unaltered natural and fixed-tape duplicates. The released sources require Python 3.11 or later and NumPy.

```shell
python verifier/score.py th07-21772154-native.tgz 21772154-root-protocol.json
python verifier/missing_observation.py th07-21772154-native.tgz
```

## Candidate rule for a future registration

Record separate outcome and state-coverage fields. Outcome qualification would still require the real per-tick game input/event tape, a CRC-sealed actuator stream, actual words for every action including the intervention, the first native contact or the entire predeclared contact-free horizon, observed endpoint stock and original clock, and an exact fixed-tape control duplicate. A missing passive pose could remain unknown only for an isolated intermediate tick outside the initial intervention, decision boundaries, contact neighborhoods, and terminal boundary. Missing mandatory evidence would leave the outcome technically indeterminate. Training that requires a per-tick pose would omit that pose. This proposed distinction has no effect on the registered 21772154 result.
