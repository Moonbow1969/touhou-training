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

## Independent original follow-up

| Verified Normal Game Start comparison | Visible Letty | Arrived with a spare | Stage 2 | Real ending | Raw Bombs | Mean paired final Stage 1 ticks |
| --- | --- | --- | --- | --- | --- | --- |
| First PPO versus behavior parent, 8 new pairs | 6/8 versus 4/8 | 2/8 versus 0/8 | 0/8 each | 0/8 each | 66 versus 63 | +1,069 [−552, +2,544] |
| Second PPO versus its first PPO parent, 4 new pairs | 3/4 versus 1/4 | 1/4 versus 0/4 | 0/4 each | 0/4 each | 32 versus 27 | +1,455 [−1,243, +3,384] |

Intervals are 95% original-pair bootstraps. Each arm lost every starting life. The first PPO's independent death-density ratio was 0.839 [0.655, 1.091]. Seven completely exact control pairs, excluding the independently verified credit that skipped a decision, gave +1,356 [−430, +2,862]. Both intervals span zero. The second PPO's death-density ratio was 0.773 [0.550, 1.258]. The progress and resource outcomes remain too uncertain for promotion.

The independent four-credit Bomb-cost shadow keeps the other logits and value exactly identical. The −0.03 cost on confirmed non-rescue spends reduced mean Bomb action probability from 1.7541% to 1.7433% on 1,161 controllable and physically stocked camera decisions. That is a 0.0109 percentage-point shift. We reserved this actor for offline comparison.

[Eight-pair outcomes and strict timing sensitivity](independent-confirmation/expanded-resource-summary.json) · [Eight-pair figure](independent-confirmation/pairs.png) · [First PPO independent Accelerator archive](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-contact-ppo-confirmation-accelerator.zip) · [First PPO independent Endeavor archive](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-contact-ppo-confirmation-endeavor.zip) · [Second PPO four-pair outcomes](generation-two-original/expanded-resource-summary.json) · [Second PPO first registered pair video](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-normal-ppo-generation-two-first-pair.mp4) · [Bomb-cost logits comparison](budget-pilot/independent-certified-shadow.json)

## More originals with a fixed update

The larger second-generation fit uses 20,770 verified decisions and 43 direct contacts from 14 strict original credits across Accelerator, Endeavor and Momentum. Two additional physical credits remain in the archive but missed the strict action-timing criterion. The same fit without Momentum used 16,819 verified decisions. We froze the larger output and registered a direct original comparison to the smaller second-generation policy.

The independent retry from the original behavior checkpoint admits 14 different strict normal credits, 21,542 decisions and 42 direct contacts. We kept the training rule and observation unchanged when increasing the cohort, and registered a separate four-pair comparison against the same original checkpoint. Both are material training runs with independent held matches. Evaluation of this retry does not mix in either earlier held roster.

[Large second-generation optimizer](three-host/report.json) · [Momentum original TRAIN archive](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-contact-ppo-momentum-train-momentum.zip) · [Larger model native registration](three-host-original/protocol.json) · [Original-root retry optimizer](root-expanded/report.json) · [Root retry native registration](root-expanded-original/protocol.json) · [Third generation original TRAIN registration](generation-three-train/protocol.json)

## Held results for larger and later updates

| Four independent pairs per comparison | Mean paired Stage 1 tick change | Visible Letty | Stage 2 | Actual Bomb use |
| --- | ---: | --- | --- | --- |
| 21,542 decisions from the original root versus its parent | +767 | 3/4 versus 2/4 | 0/4 each | 33 versus 33 |
| 20,770 decisions from three hosts versus the small second generation | −2,402 | 2/4 versus 4/4 | 0/4 each | 30 versus 36 |
| Third on-policy generation versus the small second generation | +198 | 1/4 versus 1/4 | 0/4 each | 31 versus 29 |
| 31,270 decisions from four hosts versus the original root | −762 | Available for the two primary host pairs | 0/4 each | 27 versus 31 |

The 31,270-decision update admits 21 entire strict originals from Accelerator, Endeavor, Momentum and Entropy. The four-host test recorded one fresh held pair per host. Its native-tick effect had an original-pair bootstrap interval of [−2,701, +1,268]. Every credit in the table ended in the original Stage 1 with zero spare lives. In the four-host comparison, the candidate kept four final Bombs pooled and the parent three. The original-root 21,542-decision fit reached tick 9,968 in one credit, the furthest in these paired cohorts, before a verified Game Over.

[Fitted 31,270-decision policy](root-four-host/report.json) · [Four-host matched results](root-four-host/combined-held.json) · [Momentum and Entropy raw outcomes and film](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-four-host-contact-held-secondary-21771231-21771321) · [Original root larger fit outcomes](root-expanded-original/independent-results.json) · [Three-host smaller versus larger outcomes](three-host-original/independent-results.json) · [Third generation outcomes](generation-three-original/independent-results.json)

## Host-partitioned weight averaging

Three separate optimizer processes learned from disjoint Accelerator, Endeavor and Momentum originals starting at the same protected policy. They ran on the same learner machine and each saw its assigned host's trajectories only. Their fitted output layers were weighted by 8,601, 8,218 and 3,951 exact decisions. We verified that every other tensor matched the frozen backbone. The merged actor's outputs reproduce the weighted branch logits with a maximum error of 0.0000022 across 6,534 independent shadow decisions. Compared with the pooled update from the same samples, mean total variation was 1.30% for Movement and 0.072% for Bomb. This is an offline comparison of weight averaging and pooled training, with zero original gameplay driven by the merged model.

[Worker identities, merged actor and exact comparison](federated/merged/report.json)

[Joint-ratio protocol and optimizer results](ablation/report.json) · [Protected protocol and optimizer results](protected/report.json) · [Held registration](original/protocol.json) · [Original data and hashes](../th07-ordinary-contact-expansion) · [Claude design review](https://claude.ai/chat/7bf1d0e4-51c9-4d43-94d2-81d6c510dda9)
