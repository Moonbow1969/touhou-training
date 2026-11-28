# Accelerator original snapshot 21769701

**The original reference reached Game Over at tick 730. The restored run failed its camera check at tick 160, before the registered intervention at tick 664.** This source contributes zero action-effect labels. Its 150 reference decisions and all 602 native input ticks after the base snapshot matched the closed original input journal and saved stage buffer. Normal Reimu A began the Lingering Cold practice section with zero spares, zero Bombs and Power 128. The original miss counter rose at tick 714.

| Witness | Accelerator 21769701 | Endeavor 21769536 |
|---|---:|---:|
| Native snapshot tick | 128 | 128 |
| Last matching freshly observed tick | 156 | 132 |
| First unequal native camera tick | 160 | 136 |
| Changed playfield pixels out of 10,752 | 9,476 | 9,192 |
| Mean absolute grayscale difference on a 0–255 scale | 10.75 | 12.28 |
| Changed stock HUD channel values out of 3,072 | 0 | 0 |

![Reference, restore, and pixel difference for the same original stage clock](first-divergence.png)

Across the eight completed Accelerator commands, camera bytes and sampled actions agreed through tick 156. This count includes the stored camera presented when the base snapshot first wakes. Seven subsequent camera reads also matched. Tick 160 remained the closest image among all reference frames sampled every fourth tick. The rejected packet's pixels were written before the check failed. The exception retains the tick. Its other header fields and an independently closed native journal for the interrupted seek are unavailable. The separately preserved earlier host startup error occurred before any seek camera, control or VM restore.

**Endeavor's fixed-input follow-up narrows the next test.** Across three restores, all 90 four-tick control windows matched the original keys in all 360 native slots. Native player coordinates, hitbox, stocks and miss counters agreed at all 90 fresh camera boundaries; the 30-frame tapes shared only 12 identical playfields across all three restores, with a mismatch still visible at tick 248. Each pair of XImage reads while the original was stopped agreed within its own run. A longer warm-up or a second immediate screenshot has little evidentiary support as a fix. Unmeasured simulation state and the timing of frame presentation remain possible causes. [Endeavor fixed-input original evidence](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-kvm-fixed-input-renderer-21769801)

The next bounded engineering comparison can put the same sealed words inside the guest process and remove per-decision SSH round trips. Read a presentation identifier if the original renderer exposes a validated one. Until it does, record the phase as unknown. Compare actual applied words, native player and miss state, and independently read pixels on every native decision. The subsequent fresh-guest experiment measured both input transports. [Six physical restores on Accelerator](../th07-guest-fixed-tape-21769802/README.md) Accelerator's original VM was left paused after this single source.

**Reproduction.** Download the 2,593,537-byte archive below and run `python scripts/audit_th07_accelerator_seek_exclusion.py original-derived-21769701-technical.tar.gz result.json --figure first-divergence.png`. It includes the observed reference, failed seek, partial camera tape, original source input journal, control masks, saved stage words, menu image, and clock/resource proofs. SHA-256 is `cdeea6da1342a117d5464405c9cd1d58e41d45918d1b52a744359282f6bbe859`. [Original source and interrupted restore](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-derived-21769701-technical.tar.gz) · [Machine-readable camera diagnosis](independent-camera-diagnostic.json) · [Portable verifier](../../../scripts/audit_th07_accelerator_seek_exclusion.py)
