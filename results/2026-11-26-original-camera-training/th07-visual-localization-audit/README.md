# Locating Reimu from original TH07 cameras

On three independent TH07 Normal originals, the same 22,121-parameter position probe reached **18.34 native pixels of radial RMSE from 384×448 RGB**. Keeping color at 96×112 recovered much of the improvement over the grayscale observation. One original remained difficult at low RGB. All five input comparisons use the same 521 camera-label pairs, optimizer settings and whole-original development folds. These three origins have TRAIN status in the main project.

| Current plus four-tick absolute difference | Original 21770621 | Original 21770622 | Original 21770626 | Mean across originals |
|---|---:|---:|---:|---:|
| 96×112 grayscale | 140.79 | 178.08 | 173.67 | 164.18 |
| 384×448 grayscale | 96.36 | 67.06 | 130.27 | 97.89 |
| 96×112 RGB | 14.25 | 21.18 | 88.96 | 41.46 |
| 192×224 RGB | 16.52 | 43.53 | 63.60 | 41.21 |
| 384×448 RGB | **10.61** | **15.68** | **28.74** | **18.34** |

![Held original localization error at five observed camera settings](matched-localization.png)

## Physical coordinate review

The nominal native coordinate divided by four tracks the visible Reimu torso or Focus spot in 19 manually readable original 96×112 grayscale camera frames. A twentieth case reaches the far right boundary underneath a dialogue overlay. It remains visually unresolved even though the native player state is zero. The audit includes opening, late route, upper and lower positions, left and right boundaries, and frames after the Letty glyph appears. At the current tick, the median visual-minus-native x/y offset is −0.06/+0.23 low-resolution pixels and the median radial difference is 0.75 low-resolution pixels. The earlier native `t−1` and `t−4` medians are 0.50 and 0.99 low-resolution pixels, respectively. Cases 10 and 12 visibly favor an earlier position during motion. These are rounded manual torso readings made with access to the nominal overlay. Their resolution supports the coordinate transform and leaves the internal presentation time unresolved.

[Opening frames](witnesses/coordinates-1.png) · [Late frames](witnesses/coordinates-2.png) · [Boundaries and Letty](witnesses/coordinates-3.png) · [Global extrema and dialogue](witnesses/coordinates-4.png) · [Original pixels, detail 1](witnesses/unmarked-detail-1.png) · [Original pixels, detail 2](witnesses/unmarked-detail-2.png) · [Signed image index](witnesses/signed-frame-overlay.json) · [Manual readings](witnesses/manual-sprite-review.json)

## Matched training and runtime

The original TRAIN decisions supplied the per-tick x/y measurements and native input record. Independently verified playback supplied the actual 384×448 RGB playfield. Both current and `t−4` images had to exist at their original replay ticks. Every tick from `t−4` through `t` had to stay in native state zero with unchanged misses and no active Bomb. The 521 rows split 155/207/159 by original. All network inputs are pixels. Every prediction comes from a model fitted to the other two originals using 240 updates. Compact RGB uses integer area reduction on both real images before subtraction. The only original with coverage beyond native tick 4000 has 138 rows. Its radial RMSE is 25.09 at 96×112 RGB, 52.60 at 192×224 RGB and 16.92 at full RGB. The compact arms ran after observing the first three matched inputs. Interval estimates from three origins are descriptive, and this study measures player localization only.

| RGB resolution | Model CPU p50 / p95, ms | Model CUDA p50 / p95, ms | Current frames at 15 Hz, MB/s |
|---|---:|---:|---:|
| 96×112 | 2.30 / 2.54 | 0.73 / 1.00 | 0.484 |
| 192×224 | 3.51 / 3.75 | 0.75 / 1.04 | 1.935 |
| 384×448 | 8.35 / 8.75 | 0.58 / 1.02 | 7.741 |

The timings cover 150 warmed batch-one calls with inputs already on the device, two CPU threads or synchronized RTX 4070 CUDA. Camera capture, RGB resizing, transport and policy integration have separate cost. Raw traffic counts one new RGB frame per decision. The previous frame can stay local. The TorchScript exports take `uint8 [N,2,3,H,W]` with RGB current image and absolute difference to the actual four-tick-old image, and return `float32 [N,2]` in original playfield units. We verified the saved models against their PyTorch outputs. Each export is the final three-original fit for research, and the table uses held folds. No model issued input to the game.

[Native RGB export](compact-rgb/native_rgb-localizer.ts) · [Low RGB export](compact-rgb/low_rgb-localizer.ts) · [Half RGB export](compact-rgb/half_rgb-localizer.ts) · [Full-resolution protocol and metrics](full-resolution/report.json) · [Compact protocol and metrics](compact-rgb/report.json) · [RGB capture custody and benchmark](../th07-contact-rgb-ladder/) · [Four-tick navigation auxiliary](../th07-navigation-auxiliary/)
