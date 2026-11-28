# TH07 original opening reconstruction

One engineering source used a cold retail 1.00b Normal Reimu A Game Start on Accelerator. The frozen four-head visual parent controlled all 549 decisions from tick 4 to tick 2200. Its observed opening inventory was two spare lives, three Bombs and zero Power. The original VM was restored at tick 4 and received the exact recorded action words. Each measured continuation started at one of the resulting tick-2200 checkpoints.

**Original result.** source-complete. Opening ticks 4–2200 matched in 2197/2197 complete native rows. Both copies independently verified every applied input on 2196 native ticks. The comparison covers input, prior input, original event flags, stocks, player state, position and other recorded native fields. Each camera metric includes all physically observed decision packets.

| Phase | Identical native ticks | Identical gray and HUD | Identical RGB | First contact on each copy |
| --- | ---: | ---: | ---: | --- |
| Opening | 2197/2197 | 540/550 | 540/550 | Recorded through the entire opening |
| fixed-focus-left-right | 161/161 | 40/41 | 40/41 | none within 160 / none within 160 |
| fixed-neutral | 161/161 | 41/41 | 41/41 | none within 160 / none within 160 |
| fixed-zigzag | 161/161 | 40/41 | 40/41 | 2277 / 2277 |
| learned-left | 161/161 | 41/41 | 41/41 | none within 160 / none within 160 |
| learned-right | 161/161 | 41/41 | 41/41 | none within 160 / none within 160 |

The three fixed tapes and two closed-loop direction interventions each ran from both checkpoint copies. Their scope is engineering. The original movement source, stocks and references are private native gameplay, with no training rows exported from this experiment. A single source cannot establish equivalence for other original openings. Worst-case behavior at a near-contact state requires a separate prospective test.

## Storage and timing

- origin save took 12.077 s. The overlay occupied 2,118,516,736 bytes after saving.
- live save took 12.017 s. The overlay occupied 3,540,320,256 bytes after saving.
- reconstruct save took 39.860 s. The overlay occupied 4,959,633,408 bytes after saving.

Original evidence archive SHA-256 `b25bc52ab767fd7c801e223f9dfd31f5f1e81eb7bf1e318e32e5bac2a2c1c649`, 50,417,429 bytes. The camera movie compares live and reconstructed original playfields and amplifies per-pixel differences by six. The opening plays at 4× speed and each continuation at 1×.
