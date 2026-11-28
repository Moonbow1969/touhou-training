# TH07 original pivot snapshot benchmark

Momentum replayed three fixed TH07 Normal suffixes from the earlier t128 snapshot and then from an additional pause at the exact t1020 intervention. Both methods reproduced each archived real original. For each of the three arms, the nine-direction collector's original camera packets, sampled heads, native input and event timeline matched the archived suffix. The two methods each produced the same 50 sampled suffix decisions and 200 consumed native ticks. This benchmark contributes zero new training or held samples.

| Wall time for three original arms | Seconds |
| --- | ---: |
| Restore the early snapshot and replay the prefix each time | 70.10 |
| Restore the intervention snapshot after setup | 28.32 |
| One-time intervention snapshot setup | 81.22 |
| Total with intervention setup | 109.53 |

The later snapshot reduced warm per-arm cost by a factor of 2.48. Setup included 59.04 seconds to save the state on this accumulated QCOW overlay. Under the observed serial timings, the later snapshot breaks even at about six arms. The nine-arm estimate assumes each arm costs the observed mean. The measured comparison has three arms on one original state, and the early-snapshot case ran first.

The test added 1,854,406,656 bytes to the QCOW file and retained about 15.4 MB of host benchmark data before packaging. The archived copy was verified before we released the two temporary snapshots for this experiment. The older saved states were preserved.

[Measured timing, original cameras, and original native journals](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-pivot-throughput-21769535.tar.gz). SHA-256 `37d11d1f58da5de38cf89a0d51d4f7fe885dcdf5c37195cf1bbb58389b708052`.
