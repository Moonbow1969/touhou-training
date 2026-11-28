# TH07 direction preferences from original branches

At each verified original snapshot, the nine directions were applied for eight native ticks and the frozen parent resumed control. A direction that survived without a miss for 64 native ticks was preferred to a direction that committed a miss from the same snapshot. The 90 verified original branch labels came from ten original sources. Nine sources produced mixed outcomes and provided 164 within-source pair contrasts. Each fold excludes an entire original and weights the remaining originals equally.

The reference policy is the original camera parent. The two fits use the same DPO objective, initialization, optimizer clock and Movement KL bound. One fit can learn a direction-specific bias. The other can also learn a camera-dependent residual. The reference log-likelihood terms cancel to a difference between the two learned movement residual logits at the same state. [DPO paper](https://arxiv.org/abs/2305.18290)

| Held metric | Direction-only DPO | Camera DPO |
| --- | ---: | ---: |
| Pairwise negative log-likelihood | 0.6604 | 0.7660 |
| Pair ranking by the learned residual | 65.56% | 42.13% |
| Policy probability on branches observed safe at 64 ticks | 33.03% | 32.69% |
| Same sources under the frozen parent | 32.45% | 32.45% |

At this size, visual DPO provides no reliable additional original-action preference. The pair counts share native outcomes within each of the nine held snapshots. The exported research weights were evaluated on those fixed branches without gameplay control.

[Full fit manifest and results](report.json) · [Verified same-state original cohort and branch archives](../th07-direction-contact-extension)
