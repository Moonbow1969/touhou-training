# Matched original evaluation of boss PPO with the RGB stock HUD

Twelve new controller seeds each played both policies on the same retail TH07 1.00b instance. The game starts from Normal Cold Sign “Lingering Cold” with Reimu A, 128 Power, two spares and three Bombs. Four original instances on three physical hosts sampled the same four action heads. Each policy received the same 96×112 playfield and genuine 3×16×64 RGB stock HUD. The original game RNG varied between starts.

| Policy | Originals | Native Stage Clear | Reached final spell | Mean ordinal | Strict complete controls | Median final spares/Bomb | Lives lost | Bomb units spent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parent-hud | 12 | 3 | 7 | 1.833 | 7 | 0/0 | 33 | 84 |
| boss-hud-ppo | 11 | 4 | 9 | 2.091 | 5 | 0/0 | 28 | 78 |

The per-game table includes all 24 enrollment attempts and marks technically unknown outcomes explicitly. The arm table gives observed outcomes only. The independent primary analysis uses matched seeds with both native endpoints verified; it reports the missing paired ordinal range separately.

One candidate original on Endeavor (21750606) reached the final spell, but the 500 ms control watchdog released the game at native tick 4,484. The final journal and natural endpoint were unavailable. We retained that original as unknown. The remaining eleven matched pairs averaged 1.818 for the reference and 2.091 for PPO on the registered ordinal scale. The paired improvement was +0.273 (95% paired bootstrap interval −0.455 to +1.000), with four pairs favoring PPO, three favoring the reference and four ties. The paired clear count was 3/11 versus 4/11. The five pairs with strict four-tick controls in both arms gave an ordinal difference of +0.200 (−1.000 to +1.200).

Ordinal 0 means the original ended before the second nonspell. Ordinal 1 records that nonspell, 2 the final spell, and 3 the authenticated original Stage Clear screen and native result. All physical outcomes and verified source clocks are preserved. Each credit was capped at 12,500 playable ticks with zero continues.

[Full side-by-side recording of the first registered pair](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-retail-rgb-lingering-cold-ppo-first-pair.mp4) · [Per-game outcomes, phase-entry resources and timing](physical-resources-and-controls.csv) · [Original native evidence archives](original-recordings.json) · [Frozen policies](released-binding.json) · [Precommitted roster](paired-registration.json)
