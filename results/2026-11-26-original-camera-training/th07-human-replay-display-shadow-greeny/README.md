# Physical paired display capture during a human TH07 replay

Green Spell’s previously registered TRAIN replay played once in TH07 retail 1.00b, Normal Reimu A, on Accelerator. The native replay player supplied every gameplay input. An isolated 44.1 kHz audio sink and stream were active.

At ticks 132 through 248 both registered cameras were available for all 30 windows. Each fenced image was acquired two native ticks earlier than the corresponding legacy camera. The grayscale images differed in all 30 windows. The median absolute difference was 1.74 levels on the 0–255 scale. At the median, 51.3% of pixels changed by at least one level. A substantial fraction of different bytes can therefore represent a small visual change.

The original player and cursor provided 131 consecutive, independently checked current and previous words at ticks 124–254. Those observations verified all 120 future words in the 30 four-tick action labels. The 29 adjacent pairs with authenticated fenced predecessors can support a causal history comparison. The first target has no fenced predecessor. This single-author calibration produced zero optimizer or evaluation rows.

The first menu setup stopped before replay confirmation because its extra audio-status process lacked the private Pulse socket environment. Its menu input log is separate. After explicitly binding the existing private audio socket, the sole actual playback completed normally for the full registered measurement. The recording stopped at the predeclared early window.

Raw original evidence is 2,742,120 bytes. Its SHA-256 is `98a1576e06625c5765e24e5be4a921937453859163611f50af2fadd42caa3f19`. The signed source configuration records the public author replay URL and digest. [Original camera, replay-menu and native input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-greeny-replay-paired-camera.tar.gz)
