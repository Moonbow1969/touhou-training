# TH07 Normal contact-timed PPO

Both PPO experiments use 8,601 independently reconstructed decisions from six unmodified original Normal Game Starts, split across Accelerator and Endeavor. All six training credits reached Stage 1 Game Over under the exact same behavior actor and each lost three lives. The original recorder verifies every commanded native word. The actor reproduces each stored head log-probability to within 0.000006. The contact sensor independently linked all 18 actual vulnerable contacts to a later miss, all 15 native ticks later. The source credits contain no verified successful deathbomb.

| Experiment | Movement TV | Focus TV | Shoot TV | Bomb TV |
| --- | ---: | ---: | ---: | ---: |
| Joint-ratio timing ablation | 0.287% | 0.204% | 0.052% | 0.052% |
| Per-head PPO preserving Bomb credit | 0.178% | 0.113% | 0.052% | 0 |

TV is the mean total variation distance between the miss-clock and contact-clock actors on their actual training cameras. Both reward timelines preserve the discounted return at the start of the credit. The initial joint-ratio ablation moved Bomb credit along with contact and is retained as a diagnostic.

The protected update keeps the identical miss-clock advantage for Bomb in both arms. It excludes 131 completely witnessed contact-lock intervals from the other policy factors. A shared frozen camera encoder feeds a separate learned residual for each action head. Leave-one-credit-out ridge values use the corresponding reward timing, and application-time critic logits are inherited from the original actor. Both timing arms retain bit-identical Bomb residuals. The actor-gradient cosine is 0.9954 overall and 0.9964 for Movement. Across 188 decisions 8–48 native ticks before contact the change in raw advantage has RMS 0.0560. This is a small change in actor optimization on six source episodes.

The four-pair native registration compares the complete protected update with its own behavior parent. These held games measure the full update's effect, whereas the choice of reward clock was compared on training data only. Both models generate all four action heads from game footage using the same original worker. The native registration records model identity, controller seeds, lane order and original runtime assets.

| Original Normal Game Start | Behavior parent | Full protected PPO |
| --- | ---: | ---: |
| Exact physical original finishes | 4/4 | 4/4 |
| Visible Letty | 1/4 | 4/4 |
| Reach Stage 2 | 0/4 | 0/4 |
| Original zero-Continue ending | 0/4 | 0/4 |
| Total Stage 1 final ticks | 21,406 | 26,470 |
| Actual deaths | 12 | 12 |
| Actual Bombs consumed | 29 | 32 |
| Terminal spares / Bomb per registered credit | 0/1, 0/0, 0/3, 0/1 | 0/0, 0/0, 0/2, 0/0 |

The paired average change was +1,266 native ticks (original-credit bootstrap 95% interval −78 to +2,447). The four individual changes were +951, −740, +2,945 and +1,908. Original RNG was uncontrolled, so this pilot does not establish a reproducible improvement. A second registration adds eight independent pairs with the exact same actors. A separate four-credit on-policy training cohort gives the protected actor new experience without using either held roster.

![Paired progress and actual Bomb consumption](original/pairs.png)

[Independent native outcomes and exact control evidence](original/independent-results.json) · [First registered pair at actual speed](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-normal-contact-ppo-first-pair.mp4) · [Accelerator original raw archive](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-contact-ppo-original-accelerator.zip) · [Endeavor original raw archive](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-contact-ppo-original-endeavor.zip) · [Independent eight-pair registration](independent-confirmation/protocol.json) · [Next training generation registration](next-train/protocol.json)

## Second on-policy update

All four new TRAIN games came from the exact protected PPO. Three complete exact behavior tapes supplied 5,399 decisions. The fourth original Game Over is retained in the archive. Its one skipped decision excludes it from this first follow-up update. The three training credits include nine committed misses and one witnessed on-policy deathbomb. The protected camera policy initiated the successful Bomb at contact +3 native ticks. This is a recorded sampled action and one observed rescue.

The RTX 4070 finished the paired fit in 6.515 seconds. The final protected contact-arm KL from the rollout actor was 0.001319. Timing-arm movement TV remained small at 0.133% and the Bomb distributions were identical. The fused exported affine head matches its intended residual application within 0.000001 on the export check. A separate same-camera benchmark found no material CPU inference speedup. Runtime continues to use the same 96×112 grayscale observation contract.

Four new held pairs compare this update to the actual rollout parent. Eight additional TRAIN originals on separately bound cores grow the authenticated exposure from that parent and measure higher concurrent native throughput. Held outcomes never enter the optimizer.

[Second update checkpoint and results](generation-two/report.json) · [Complete original contact ledger](next-train/direct-contact-summary.json) · [TRAIN original archive on Accelerator](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-contact-ppo-next-train-accelerator.zip) · [TRAIN original archive on Endeavor](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-contact-ppo-next-train-endeavor.zip) · [Second generation native protocol](generation-two-original/protocol.json) · [Additional TRAIN protocol](scale-train/protocol.json)

[Joint-ratio protocol and optimizer results](ablation/report.json) · [Protected protocol and optimizer results](protected/report.json) · [Held registration](original/protocol.json) · [Original data and hashes](../th07-ordinary-contact-expansion) · [Claude design review](https://claude.ai/chat/7bf1d0e4-51c9-4d43-94d2-81d6c510dda9)
