# Ordinary TH07 survival and Bomb timing

All four paired seeds reached Game Over in Stage 1 under both policies. The movement PPO's last life lasted **752 native ticks on average**, compared with **3,015** for its parent. That difference accounts for 2,263 of the 2,389 ticks lost per credit. The first native miss came later in two pairs and earlier in two.

| Controller seed | Parent first miss | PPO first miss | Parent final / PPO final tick | Genuine Bomb use during shared clock, parent / PPO | Additional parent Bomb use |
|---|---:|---:|---:|---:|---:|
| 21753201 | 3,116 | 1,676 | 7,078 / 4,737 | 6 / 5 | 3 |
| 21753202 | 2,062 | 3,449 | 6,342 / 4,718 | 6 / 6 | 1 |
| 21753203 | 1,826 | 2,235 | 6,236 / 4,354 | 8 / 7 | 1 |
| 21753204 | 2,257 | 2,161 | 7,268 / 3,560 | 6 / 4 | 3 |

![Individual life durations and native Bomb spending](lives-and-bombs.png)

**Eight of the twelve fewer Bombs came from having less time alive.** The parent spent 34 in total, including eight after the other policy's last observable Stage 1 tick. Over the 17,353 original ticks for which both policies had observations at the same stage clock, the parent spent 26 and the movement PPO spent 22. The game replenishes Bombs after life loss, so equal stage clocks can have different stock histories.

| During those 17,353 ticks per arm | Parent | Movement PPO |
|---|---:|---:|
| Native ticks with a verified positive previous Bomb stock | 10,894 | 11,970 |
| Genuine Bomb uses with a verified positive previous stock | 25 | 21 |
| Uses per 10,000 such ticks | 22.95 | 17.54 |
| Decisions with Bomb stock | 2,726 | 2,995 |
| Sampled X requests on those decisions | 42 (1.54%) | 39 (1.30%) |
| Average frozen model probability of X on those decisions | 1.55% | 1.58% |
| Decisions with neutral direction on those decisions | 33.42% | 32.49% |

The native use counter records one additional genuine spend per arm where the previous tick's stock was unavailable. There was one unknown previous-stock tick for the parent and two for PPO in this interval. The matched-clock spend rate difference was −5.40 per 10,000 verified stocked ticks (paired 95% bootstrap interval −10.81 to +3.17). Sampled X fell by 0.239 percentage points (−0.950 to +0.402). The model's mean X probability changed by +0.027 points (−0.061 to +0.120). The shift in the mix of neutral and moving decisions accounts for −0.001 points of the observed X difference. The two models saw different camera frames; these comparisons cannot establish that any given dodge or Bomb would have saved a life.

**Losses with Bombs still available rose from 1/12 to 8/12.** Across the 120 native ticks ending at each of the twelve misses per arm, the parent had 120 verified stocked ticks and PPO had 960. Both issued zero X requests and spent zero Bombs in those windows. Inventory alone cannot establish whether a particular tick permitted casting. Through the earlier first miss in each pair, genuine Bomb spending was 11 under each policy. The mean first-life difference was +65 ticks (−978 to +1,016), the second-life difference was −191 (−656 to +482), and the last-life difference was −2,263 (−2,717 to −1,810). The final original state followed the fatal miss by 16 ticks in every credit. Removing those ticks from the matched-clock comparison leaves all spend counts unchanged.

This is a retrospective analysis of four independent controller seeds with two arms per seed. The game RNG and action-conditioned game states can diverge. The windows were written down after the original outcomes were known and before calculating the new window estimates. Intervals enumerate all 256 paired whole-seed bootstrap resamples. Neither individual ticks nor adjacent deaths are treated as independent replicates. Every original sampled mask was checked against current and previous native input slots, and official cumulative use and miss counters were reconciled to the sealed per-credit records. Each source remains held. [Signed window plan](analysis-plan.json) · [All windows, nine directions and bootstrap estimates](diagnostic.json) · [Original scores and downloadable native tapes](../README.md)

To reproduce, put both original source ZIPs' seed directories under `study/raw`, copy the published `independent-intake` and `independent-results.json` into `study`, and copy the [original registration](../../game-start-eval-protocol.json) to `study/protocol.json`. Run from the repository root with Python 3.11+, NumPy and Matplotlib.

```sh
python scripts/diagnose_th07_ordinary_bomb_exposure.py --study study --plan results/2026-11-26-original-camera-training/th07-phase-locomotion-ppo/game-start/bomb-timing-diagnostic/analysis-plan.json --output diagnostic.json --figure lives-and-bombs.png
```
