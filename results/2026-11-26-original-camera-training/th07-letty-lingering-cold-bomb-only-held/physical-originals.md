# Native Bomb use after freezing movement, focus and shot

Eight new controller seeds each played both policies on the same retail TH07 1.00b instance. The practice section starts from Normal Cold Sign “Lingering Cold” with Reimu A, 128 Power, two spares and three Bombs. Four original instances on three physical hosts sampled the same four action heads. Each policy received the same 96×112 playfield and genuine 3×16×64 RGB stock HUD. The original game RNG varied between starts.

| Policy | Originals | Native Stage Clear | Reached final spell | Mean ordinal | Strict complete controls | Median final spares/Bomb | Deaths with Bomb / all deaths | Bomb units spent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parent-hud | 8 | 2 | 8 | 2.250 | 4 | 0/0 | 4/22 | 60 |
| bomb-only-ppo | 8 | 2 | 6 | 2.000 | 3 | 0/0 | 6/21 | 60 |

All 16 scheduled originals reached verified native endpoints. The mean paired progression change was −0.25 phases, with a paired bootstrap 95% interval of −1.00 to +0.50. Two seeds favored the candidate, two favored the parent, and four tied. Only two pairs had exact control timing under both policies. The primary result uses the eight observed pairs. [Independent scores and uncertainty](independent/)

The original consumed all nine directional inputs under both policies. The Bomb key was down on 749 of 39,364 verified original ticks for the parent (1.90%) and 877 of 35,157 for the candidate (2.49%). The two policies each spent 60 actual Bombs. Replaying the same 1,172 held observations through both networks produced identical movement, focus and shoot logits. On the 692 observations with a Bomb in stock, the mean probability of requesting Bomb rose from 1.85% to 2.65%. On the 480 observations with empty stock, it rose from 2.09% to 2.71%. [Native control frequencies](original-nine-direction-input.json) · [Same-camera policy comparison](same-camera-bomb-policy-comparison.json)

Ordinal 0 means the original ended before the second nonspell. Ordinal 1 records that nonspell, 2 the final spell, and 3 the authenticated original Stage Clear screen and native result. All physical outcomes and verified source clocks are preserved. Each credit was capped at 12,500 playable ticks with zero continues.

[Full side-by-side recording of the first registered pair](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-retail-lingering-cold-bomb-only-first-pair.mp4) · [Per-game outcomes, phase-entry resources and timing](physical-resources-and-controls.csv) · [Original native evidence archives](original-recordings.json) · [Frozen policies](released-binding.json) · [Precommitted roster](paired-registration.json)
