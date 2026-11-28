# Endeavor ordinary TH07 movement cadence

The frozen four-head policy ran six complete TH07 1.00b Normal Reimu A Game Starts across two registered seed blocks. All six ended in Stage 1 Game Over with zero continues. Native input and official replay agreed on every compared current and previous key word. Replaying the captured images and RNG on the original Endeavor CPU reproduced all 36,660 sampled head outputs and every logged log-probability and value exactly.

| Seed | Move hold | Terminal native tick | Bombs spent | Maximum camera to apply, ms | Protocol eligibility |
|---|---:|---:|---:|---:|---|
| 21772201 | 4 | 6,957 | 9 | 23.033 | Eligible |
| 21772201 | 8 | 4,108 | 8 | 20.922 | Eligible |
| 21772201 | 16 | 6,690 | 8 | 20.712 | Eligible |
| 21772204 | 16 | 3,993 | 6 | 425.383 | 12 responses exceeded 100 ms |
| 21772204 | 8 | 6,777 | 9 | 20.649 | Skipped t5764 |
| 21772204 | 4 | 8,153 | 9 | 384.371 | Skipped t1736 and three responses exceeded 100 ms |

At t3788 the M16 controller held the physical game while awaiting input for 425.383 ms from camera to apply. The action was still applied at t3788. Its 997 complete windows were all four native ticks long. The earlier physical verifier and the preregistered latency limit measure separate properties.

Endeavor executed 36,678 Stage 1 ticks in 857.53 seconds of game-controller time. The six sequential launches through final verification took 1,070.47 seconds, yielding 34.26 native ticks/s end to end. All 168 source members, 100,452,634 bytes in total, passed custody checks. Each file under `members/` is the original source-transfer manifest and includes SHA-256 for the captured camera, native journal, applied words, official replay, contact observer and settlement images.

The [protocol admission ledger](protocol-admission.json) lists each exception and the matching timestamp. [Physical timings](physical-cost.json) and the [original dispatch ledger](cadence-dispatch.jsonl) give the two elapsed-time denominators. The [same-host replay script](audit_cadence.py) accepts the original case directory and frozen TorchScript actor. The central screen combines eight registered blocks across three hosts.
