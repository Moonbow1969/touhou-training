# Original TH07 control-response qualification

Two Endeavor originals in the previous registered comparison were lost when the controller did not return an action within 500 ms. The request delay increased by 635 ms at native tick 68 and by 996 ms at tick 4,212. Those results remain unknown in the prior comparison.

The new observer reports whether `poll` timed out, was interrupted or saw an input error. Its default response budget stays at 500 ms. A separate 1,500 ms qualification uses a bounded companion guard that still resumes the original if the controller exits or stalls beyond the allowance.

An isolated stock Normal Game Start on Endeavor injected a 1,050 ms wall delay before the frozen parent's action at decision 16. The genuine game remained at native tick 68 for 1,054.146 ms and consumed the registered action on resume. The full Game Over at native tick 6,996 verified all 1,748 four-tick windows, with zero skipped decisions. This demonstrates tolerance of the injected delay in one original credit and does not measure normal tail latency across the cluster.

[Original recording, replay and raw controls](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-normal-control-watchdog-1500ms-original.zip) · [Measured event](result.json) · [Witness implementation](source/)
