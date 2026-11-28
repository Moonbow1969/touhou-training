# Native Letty damage labels for the four-host root PPO sources

The eight selected Normal Reimu A TRAIN originals supplied 706 strictly positive same-phase health changes. Of 58,910 recorded playback ticks, 58,788 matched original consumed inputs, stock, score, player pose and state. Each accepted drop has two consecutive matched ticks, a stable boss identity and health scale, and a true original attack timer advancing by one tick before its deadline.

Ten of the original 21 credits showed the registered Letty name glyph. The selection took the deepest credit from each of the four represented hosts, then filled the eight places by descending terminal clock. The coverage below counts only intervals with both ends in an explicit recognized native phase. A dash denotes no admissible interval. All eight observations label previously collected TRAIN inputs.

| Seed | Original host | Verified ticks / observed | First nonspell HP | Lingering Cold HP | Positive ticks |
|---|---|---:|---:|---:|---:|
| 21770623 | Accelerator | 8632/8647 | 4446 | 232 | 202 |
| 21770622 | Endeavor | 8082/8102 | 2697 | 0 | 105 |
| 21771314 | Entropy | 6847/6858 | 1350 | — | 42 |
| 21771223 | Momentum | 6499/6517 | 1256 | — | 46 |
| 21770636 | Endeavor | 8037/8053 | 4274 | — | 142 |
| 21770631 | Accelerator | 7837/7853 | 3056 | 147 | 103 |
| 21770632 | Endeavor | 6445/6459 | 1348 | — | 45 |
| 21771222 | Momentum | 6409/6421 | 806 | — | 21 |

![Observed health drops per original source](verified-health-drops.png)

Positive amounts are lower bounds on directly witnessed damage. Missing native ticks, undocumented helper subroutines, ambiguous terminal drops, life callback transitions and timer jumps are excluded. HP loss is associated with the original action interval and can also arise from an earlier projectile or an ongoing Bomb. The data do not identify which button caused each hit.

The optional bonus-clock sensitivity retains only intervals where a secondary capture-bonus counter also advances. In the original executable that counter stops after a spell loses capture eligibility. The primary labels still require the enemy attack timer to advance and both bonus-eligibility reads to be zero whenever the bonus clock remains flat.

[Original records, per-source replays and complete verification inputs](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-eight-root-parent-letty-hp-labels.zip)
