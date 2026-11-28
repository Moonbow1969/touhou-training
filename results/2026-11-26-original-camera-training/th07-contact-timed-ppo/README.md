# TH07 Normal contact-timed PPO

Both PPO experiments use 8,601 independently reconstructed decisions from six unmodified original Normal Game Starts, split across Accelerator and Endeavor. All six training credits reached Stage 1 Game Over under the exact same behavior actor and each lost three lives. The original recorder verifies every commanded native word. The actor reproduces each stored head log-probability to within 0.000006. The contact sensor independently linked all 18 actual vulnerable contacts to a later miss, all 15 native ticks later. The source credits contain no verified successful deathbomb.

| Experiment | Movement TV | Focus TV | Shoot TV | Bomb TV |
| --- | ---: | ---: | ---: | ---: |
| Joint-ratio timing ablation | 0.287% | 0.204% | 0.052% | 0.052% |
| Per-head PPO preserving Bomb credit | 0.178% | 0.113% | 0.052% | 0 |

TV is the mean total variation distance between the miss-clock and contact-clock actors on their actual training cameras. Both reward timelines preserve the discounted return at the start of the credit. The initial joint-ratio ablation moved Bomb credit along with contact and is retained as a diagnostic.

The protected update keeps the identical miss-clock advantage for Bomb in both arms. It excludes 131 completely witnessed contact-lock intervals from the other policy factors. A shared frozen camera encoder feeds a separate learned residual for each action head. Leave-one-credit-out ridge values use the corresponding reward timing, and application-time critic logits are inherited from the original actor. Both timing arms retain bit-identical Bomb residuals. The actor-gradient cosine is 0.9954 overall and 0.9964 for Movement. Across 188 decisions 8–48 native ticks before contact the change in raw advantage has RMS 0.0560. This is a small change in actor optimization on six source episodes.

The four-pair native registration compares the complete protected update with its own behavior parent. These held games measure the full update's effect, whereas the choice of reward clock was compared on training data only. Both models generate all four action heads from game footage using the same original worker. The native registration records model identity, controller seeds, lane order and original runtime assets.

[Joint-ratio protocol and optimizer results](ablation/report.json) · [Protected protocol and optimizer results](protected/report.json) · [Held registration](original/protocol.json) · [Original data and hashes](../th07-ordinary-contact-expansion) · [Claude design review](https://claude.ai/chat/7bf1d0e4-51c9-4d43-94d2-81d6c510dda9)
