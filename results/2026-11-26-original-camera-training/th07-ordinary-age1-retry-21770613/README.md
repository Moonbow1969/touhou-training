# Rechecking an original TH07 display write across a native tick transition

The earlier camera study missed 26 of 600 pre-forward one-tick-old frames. At 25 decisions, a physically observed read crossed into or out of the intended native tick. At the remaining decision, adjacent reads saw ticks 1610 and 1612. None of those misses was a late publication. Nineteen missing native read clocks had the same remainder, 51, modulo 120. The upstream cause of that periodicity remains unmeasured. [Prior read and write evidence](prior-unavailable.json)

New independent Normal Reimu A TRAIN seed 21770613 played through Game Over on Stage 1 at tick 6744. The original six-title parent controlled all 1,685 decisions from its legacy camera. The original replay and current/previous native input slots passed verification. The credit began with two spare lives and three Bombs; three misses and nine real Bomb spends left zero spares and zero Bombs. Stage 2 arrival was 0/1.

The passive observer attempted one additional read when the original XGetImage and the native tick commit overlapped. Admission required the same original framebuffer write before both X reads, byte-identical 96×112 gray and 3×16×64 HUD, a stable native clock on both sides of the second read, independently witnessed original input words, and timely readiness. The measured age describes the clock during pixel readback. Internal simulation time remains unknown.

| Readiness by original model invocation | Single physical read | With one conditional reread |
|---|---:|---:|
| Image compressed and flushed, source ordinal certified inside producer | 1,640/1,653 | 1,652/1,653 |
| Complete public offset/metadata receipt conservatively proven readable | 166/1,653 | 171/1,653 |
| Offset/metadata publication time indeterminate | 1,474 | 1,481 |
| Missing stable one-tick-old read | 13 | 1 |

There were 13 verified identical-image rereads and 12 additional distinct eligible decisions. Tick 5896 remained unavailable. On the same early tick interval as the prior case, 598/600 first reads and 600/600 after retry had a timely flushed payload. Across the full credit, the corrected read ended a median 16.316 ms before the original forward. The flushed image was available a median 15.914 ms before that forward. Those readiness figures apply to this single recorded parent path.

The compact stream timed image flush but logged immediately before flushing its separate offset/metadata record. The next event on that same thread provides a conservative upper bound for public receipt visibility. The exact post-flush timestamp is missing for this case; consequently 1,481 public receipts are indeterminate at decision time. The prospective code patch adds a separate signed timestamp after both flushes and was compile-tested separately. This trajectory retains the original deployed bytes.

Combined raw source used 33,884,179 bytes (including 14,409,637 compressed camera bytes) against a 120 MiB cap. All original observations and selected native timing windows are available in the [source archive](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-age1-retry-21770613.zip). [Prospective protocol](protocol.json) · [Result](continuous-result.json) · [Window-by-window comparisons](per-window.json)
