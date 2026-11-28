# TH07 full-color replay contact windows

The original TRAIN controller played the Japanese retail release of Perfect Cherry Blossom 1.00b on Normal with Reimu A. Its replay is the game's own recording. The replay player supplied every gameplay action in the measurement. A separate process read the original replay state and physical X11 window on the same machine.

For seed 21770621 the three genuine original contacts occurred at ticks 2260, 2583 and 3885. Each had 49 of 49 registered 384 × 448 RGB images across the ±24-tick window. The three fixed controls, each 120 ticks earlier, also had 49 of 49. The control at 2463 fell in native player state 3 after an earlier loss. The other two controls were in state 0.

The recorder observed 318 ticks including guard frames, with 297 distinct RGB hashes. Twenty-one of the 312 adjacent native tick pairs displayed identical pixels. Replay advanced at 57.27 native ticks/s between ticks 2 and 3915. The median within-window camera interval was 16.66 ms. A frame's timestamp refers to a clock-bracketed read of the actual display. The game’s internal render submission time was unavailable.

## Reproduce the measurements

Download and unzip the original records, SHA256 `77f35fe33c04d0f8cb5855142dbd64fb311d23060e674cc5f72cf81de5d40ae4`. The ZIP contains the original controller replay, native inputs and resource events, plus the replay camera payload and timing logs. The source archive contains independently zlib-compressed RGB images. The frame index provides the offset, compressed length and decompressed byte hash for each image. [Original case 21770621](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-contact-rgb-21770621.zip)

With Python, NumPy and Pillow installed, run these commands from the repository root. Use the directory where the ZIP was extracted in place of `CASE`.

```sh
TOOL=tools/rollout-worker-probe/th07-retail100b/replay-color-contact
python "$TOOL/verify.py" CASE --original CASE/ordinary
python "$TOOL/audit_native.py" CASE CASE/ordinary
```

The physical reader brackets a single XGetImage with matching original state, clock, input cursor, previous/current words and positions. The first 961 ticks of the alignment check are independent of the later target windows. Game Start player state aligns at the same replay tick. The current and previous playback input words align one tick earlier in the ordinary original journal. All 318 accepted camera gates and all 3,919 unfiltered replay state records match the ordinary source under this mapping. Source readouts with ambiguous player state stay outside the state-comparison denominator.

Four deterministic within-source representations are available in the verifier. They retain native RGB, convert to gray, reduce gray to 96 × 112, and retain one small gray image per four original ticks. The included motion statistic describes local pixel change before each contact or control. One original cannot establish predictive accuracy.
