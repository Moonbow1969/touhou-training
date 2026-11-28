# Which original replay images were available on time?

One independent original TH07 Stage 1 playback of Green Spell's signed TRAIN replay registered every adjacent full framebuffer write around 30 four-tick decisions. All 136 writes from ordinal 0 through 135 have exact original X request order, image payload, server-ordered read confirmation and post-publication clock. The genuine human replay ran continuously.

| Native tick sampled around the image read | Published by both the original legacy capture end and the next input | Published by the next input |
|---|---:|---:|
| Same tick (age 0) | 0/30 | 28/30 |
| One tick earlier | 30/30 | 30/30 |
| Two ticks earlier | 28/30 | 28/30 |

No target provides all four conditions by the legacy deadline. Among 28 unique same-tick frames, publication was 0.725 to 14.480 ms later than legacy camera completion, with a median delay of 1.322 ms. Age 1 was available a median 14.000 ms earlier and age 2 a median 32.486 ms earlier. Two age-0 and two age-2 ticks lacked a unique qualified source. Under the separate later deadline, 26 targets provided all four conditions, of which 22 also had a complete predecessor. These later images cannot be presented retrospectively as available at the original legacy camera time.

The 136 synchronous observer reads allowed a common X-server-milliseconds-to-host-monotonic offset interval of 1.022–1.604 ms. An independent completed native read before and a current-tick read after the entire mapped event interval identified the game's native tick for 26 of the 136 X-server processing events. Every event preserves its server timestamp, receive timestamp, current and previous keys, and image-read timing. A game's internal render or submission tick remains unobserved. The table above uses verified read-clock ages.

The study recorded 139 consecutive native ticks (116–254). Original archives and strict row-level eligibility remain available for independent reproduction. The source contains no additional policy/Game Start outcomes. The compressed physical record is 3,352,703 bytes, SHA-256 `22a83c617a9d5b912f5050e6fbd794e3ebb010cab4e206a61c604c12ba9b39d1`. [Download the original framebuffer and native evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-greeny-replay-adjacent-blits.tar.gz)
