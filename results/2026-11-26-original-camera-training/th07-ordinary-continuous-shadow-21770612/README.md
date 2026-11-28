# Continuous camera timing during an original Normal Game Start

One TH07 retail 1.00b Normal Reimu A TRAIN Game Start on Accelerator. The unchanged six-title visual parent provided every move, focus, shot and Bomb from its legacy camera. The observer ran on the same isolated three-core allocation. It armed at tick 128 and recorded through tick 2528. The policy continued until Game Over at tick 6533, with three misses, eight Bombs used and zero spares or Bombs remaining. All 1,633 decisions passed independent original replay and native slot verification.

The observer saw 2,404 server-certified framebuffer reads. Of those, 2,355 had matching stable original stage clocks and inputs on both sides of the read. Forty-six crossed a native tick and three lacked a verified bracket. The frame read age measures the original clock when the screen pixels were read. The simulation timestamp that produced those pixels is unknown.

| Camera source | Ready before forward, of 600 | Gray images differing from legacy | Median lead before forward | Ready before command, of 600 |
|---|---:|---:|---:|---:|
| Fixed display ordinal | 575 | 46 | 15.841 ms | 575 |
| Same native tick at read | 45 | 1 | 0.182 ms | 50 |
| One native tick earlier at read | 574 | 46 | 15.824 ms | 574 |
| Two native ticks earlier at read | 592 | 591 | 32.795 ms | 592 |

All 600 scheduled legacy decisions occurred. Each candidate display read required matching original input words, an original MIT-SHM write followed by the observer's XGetImage in X server order, and a publication certificate available at the stated deadline. Five same-tick frames arrived between model invocation and command send. Full-source evidence used 49,851,231 bytes. Stage 2 arrival was 0/1 for this original.

[Prospective registration](protocol.json) · [Machine-readable result](continuous-result.json) · [Per-window comparison](per-window.json) · [Original camera data, replay, native controls and publication records](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-continuous-original-21770612.zip)
