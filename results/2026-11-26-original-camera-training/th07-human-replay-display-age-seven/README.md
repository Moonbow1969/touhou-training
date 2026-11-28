# Three matched camera inputs from native human TH07 replay

Eight fixed human TRAIN authors each contributed an early and mid-stage window of the original retail TH07 Stage 1, Normal Reimu A. Seven authors played through both windows in a single real playback, while Green Spell's independent early and middle calibrations used one playback apiece. Every target that enters the shared manifest uses the same human label and the same physical replay within each of its three camera conditions.

**362 matched targets retained both legacy and read-age 1 and 2 histories at exactly t−4 and t.** The early window contributed 192/240 and the middle window 170/240. Before the predecessor requirement, 205/240 early and 180/240 mid-stage targets supplied all three images. The manifest contains the exact tick, four documented future native key words, both frame digests in each regime, and the native display ordinals. Its raw paths are relative to the data root that contains these study directories.

| Author | Host | Early matched histories / 30 | Mid-stage matched histories / 30 | Original sources |
|---|---|---:|---:|---|
| Green Spell | Accelerator | 26 | 28 | [Early](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-greeny-replay-adjacent-blits.tar.gz) · [Middle](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-greeny-mid-replay-adjacent-blits.tar.gz) |
| lipers | Accelerator | 30 | 30 | [Both](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-age-two-windows-author-02.tar.gz) |
| STL | Endeavor | 18 | 6 | [Both](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-age-two-windows-author-03.tar.gz) |
| SEO | Accelerator | 26 | 30 | [Both](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-age-two-windows-author-09.tar.gz) |
| Talaysen | Endeavor | 12 | 8 | [Both](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-age-two-windows-author-11.tar.gz) |
| SpanishInquiry | Accelerator | 30 | 30 | [Both](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-age-two-windows-author-12.tar.gz) |
| Sitha | Endeavor | 20 | 8 | [Both](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-age-two-windows-author-13.tar.gz) |
| GuppyForce | Accelerator | 30 | 30 | [Both](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-age-two-windows-author-14.tar.gz) |

All three images had to be published before both the end of that same-tick legacy capture and the last independently verified current-tick observation before the next input. Image age describes the verified native clocks bracketing its physical read. Raw evidence preserves framebuffer write order, server timestamps, the original current/previous keys and latency bounds; the engine's internal render tick is unknown. Diagnostic same-tick and next-input-only observations remain separately labeled. Uncertain ages, missing frames and gaps in the previous-frame history remain excluded from all three conditions together.

The legacy and two delayed visual inputs share the exact same 96×112 grayscale camera geometry. Only the signed human TRAIN sources appear here. No human-held author, original Game Start performance or exposure to the next control enters the matched inputs. These retained observations are clustered within eight authors and two short regions, and cannot establish a Stage 2 rate.

The indexed physical evidence contains nine archives totaling 47,813,052 bytes. Each bounded author archive has a verified release hash. The independent Green Spell mid-stage source also retains a read-only sensor ABI correction on the same original playback. Reproduction tools are under `tools/rollout-worker-probe/th07-retail100b/presentation-witness/replay/age`.
