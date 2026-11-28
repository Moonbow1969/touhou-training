# An ordinary TH07 actor receives the exact preceding-tick camera before inference

Normal Reimu A TRAIN seed 21770614 used the unchanged six-title visual parent through its real Game Over at Stage 1 tick 4120. The parent supplied all 1,029 actions from the legacy camera. The game started at two spare lives and three Bombs. Three deaths and six Bomb spends left zero spares and zero Bombs, with zero continues. Stage 2 arrival was 0/1.

**All 997 eligible decisions received an independently verified image and display certificate before the original model invocation.** The actor checked a four-cell immutable file ring at native ticks 132 through 4116 inclusive. For each target it opened the expected one-tick-old slot, read the entire 13,944-byte packet, checked the native clocks and validity flags, hashed its contents and timestamped completion. Every hash agreed with the independently archived X server write and read sequence, both original key words, metadata, grayscale playfield and color stock HUD. Of 997 received packets, 986 came from one read and 11 from an identical-image read of the same display write. There were 996 complete consecutive four-tick frame pairs. On 102 decisions the shadow gray differed from the legacy gray.

| Measured in this original | Median | P99 | Maximum |
|---|---:|---:|---:|
| Consumer open, read, validate and hash | 0.0775 ms | 0.1008 ms | 0.1365 ms |
| Camera read completion to original forward | 16.4375 ms | 18.3649 ms | 21.2872 ms |
| Actual consumer acknowledgment to original forward | 0.0013 ms | 0.0021 ms | 0.0097 ms |

The game advanced 59.94 native ticks per active second. The previous separate physical run without the consumer measured 59.96. These are single-credit runtime observations. Archive custody covered 22,264,290 bytes against the 120 MiB limit. Gameplay performance under the acknowledged camera remains untested. The historical input's measured age is tied to the read of the native stage clock; internal render submission age was unobserved.

[Protocol](protocol.json) · [Consumer smoke and negative controls](smoke-result.json) · [Full result](actor-ack-result.json) · [Per-decision acknowledgments](actor-ack-windows.json) · [Full native and display source, original replay and camera timelines](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-external-ack-21770614.zip)
