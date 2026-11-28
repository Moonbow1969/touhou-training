# TH07 four-host ordinary Game Start Movement ablation

Retail TH07 1.00b Normal Reimu A started with two spare lives and three Bombs. Both actors used the same exact-age visual cache, including identical missing-image behavior. The candidate replaced only Movement with the trained wide-history output. Focus, Shoot, Bomb, and value match the shared-cache root bitwise on identical inputs. All four actions were still sampled in both arms. No credit continued. [Actor and complete image-bank checks](../th07-wide-movement-root-heads)

| Host | Reference ticks | Movement-only ticks | Paired difference | Actual Bombs, reference / candidate | End spare lives / Bombs, reference → candidate |
|---|---:|---:|---:|---:|---|
| Accelerator | 7,215 | 4,986 | −2,229 | 8 / 7 | 0/0 → 0/2 |
| Endeavor | 6,911 | 3,506 | −3,405 | 9 / 6 | 0/0 → 0/0 |
| Momentum | 4,341 | 6,635 | +2,294 | 6 / 8 | 0/3 → 0/0 |
| Entropy | 6,705 | 5,133 | −1,572 | 8 / 7 | 0/0 → 0/2 |

All eight runs ended at the native Stage 1 Game Over screen with three actual losses. Both arms reached Stage 2 in 0 of 4 credits. All four pairs average −1,228 ticks, with Letty visible in 3 reference credits and 1 candidate credit. The Momentum reference observer took 158.83 ms in its slowest call, above the prospectively recorded 100 ms ceiling. Its genuine terminal remained in the all-endpoint sensitivity readout. The other seven credits passed the physical gate. Across the three fully qualified pairs, Movement-only averaged −2,402 ticks, reached Letty 0/3 versus 3/3 and increased Stage 1 deaths per 1,000 ticks from 0.432 to 0.661.

The paired subset falls one short of the four-pair strict screen. All three qualified pairs and the prespecified all-endpoint sensitivity give an adverse signal. We stopped work on this particular export before any larger PPO budget. Independently reconstructed policy outputs, gameplay timing, native resources, and the complete comparison remain in the source records.

[Original results](four-host-results.json) · [A/E inputs](protocol-accelerator-endeavor.json) · [M/E inputs](protocol-momentum-entropy.json) · [Four-host native camera video and raw evidence](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-movement-only-four-host-original)
