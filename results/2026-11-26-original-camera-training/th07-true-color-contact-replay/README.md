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

## Two follow-up originals

Sources 21770622 and 21770626 were ordinary TRAIN credits recorded on Endeavor. Their official replays were measured sequentially on the same isolated Accelerator lane. Original player state, consumed keys and resource changes were verified independently for each replay. All nine registered contacts across three sources reproduced the native 0→2 transition, followed 15 native ticks later by a committed loss.

| Original TRAIN seed | Contact and control images | Distinct RGB / acquired with guard frames | Wall seconds | Native ticks/s | Exact saved gate input matches |
|---|---:|---:|---:|---:|---:|
| 21770621 | 294/294 | 297/318 | 68.32 | 57.27 | 318/318 |
| 21770622 | 293/294 | 289/317 | 136.15 | 62.26 | 317/317 |
| 21770626 | 293/294 | 295/316 | 69.04 | 56.03 | 316/316 |

The two unknown images were 21770622 at tick 5076, six ticks after contact, and 21770626 at tick 3300, six ticks before contact. The first two captures have all pre-contact frames. The last has 71 of its 72. Across all captures, 215 of the 216 registered pre-contact ticks have verified images. Sixty-Hz native clock progression sometimes displayed consecutive identical frames. The record gives per-source timing and exact duplicate counts.

The 21770626 original had 0, 1 and 3 Bombs at the three separate contacts. All nine contacts in the full sample committed a miss. Data from these three ordinary sources retain their original TRAIN role. Replaying them adds image evidence for the same original events.

Each ZIP preserves original source and replay evidence and can be passed to the same verifier commands above. [Original case 21770622](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-contact-rgb-21770622.zip) · [Original case 21770626](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-contact-rgb-21770626.zip) · [Three-original summary](three-originals.json)
