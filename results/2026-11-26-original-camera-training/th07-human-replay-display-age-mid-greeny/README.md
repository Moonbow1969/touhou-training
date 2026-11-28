# Mid-stage original three-camera proof

Green Spell's registered TH07 retail Normal Stage 1 replay produced 136 consecutive original framebuffer write receipts around ticks 2196–2312. Of 30 registered targets, 29 had the legacy capture and original frames with read-clock ages one and two. In 28 cases all three also had a qualified previous frame at exactly t−4. At the original legacy deadline, only one target offered a uniquely verified same-tick frame, and it lacked a matching predecessor.

The first sensor ELF failed to load because its C library symbol required glibc 2.38. The updated sensor replaced the numeric argument parser with a comparison against the two registered tick values. The build amendment preserved the initial failure, and the corrected read-only observer joined the same original playback before its registered window. Its native trigger was observed at tick 2112 and the display marker and input slots were independently confirmed at tick 2184. There was one actual playback and no added game inputs.

The audit covers 139 consecutive native ticks 2180–2318. It retained both current and previous original keys, 30 actual future four-tick human input windows, per-frame screen order and deadlines. The two earlier images are labeled by the native clock bracketing the read of one confirmed framebuffer, while the game's internal render tick remains unknown.

The raw package is 3,812,159 bytes with SHA-256 `fd23d4a5a476bfc9c11356385f2b8d1fedca44a2217350b5a0ee7bed8834c590`. [Download the original two-clock, pixel and input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-greeny-mid-replay-adjacent-blits.tar.gz)
