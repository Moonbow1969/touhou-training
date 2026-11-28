# TH07 two-pair visual-history runtime witness

Each original Normal Reimu A Game Start sampled all four action heads. The current actor and wide actor each have their own frozen Movement and Focus residual. Shoot, Bomb and value share the parent outputs. The wide actor uses available camera features at exact ages of 4, 12 and 24 original ticks. All missing features use the current image embedding inside the model. The native clock determines packet order only.

| Host | Original seed | Actor | Stage 2 | Stage 1 ticks | First miss tick | Bombs used | Exact full control windows |
|---|---|---|---:|---:|---:|---:|---|
| Accelerator | 21770911 | current | 0 | 4796 | 3059 | 6 | 1198/1198 |
| Accelerator | 21770911 | wide | 0 | 5092 | 3084 | 8 | 1272/1272 |
| Endeavor | 21770912 | wide | 0 | 6220 | 3344 | 6 | 1554/1554 |
| Endeavor | 21770912 | current | 0 | 3357 | 2305 | 4 | 838/838 |

The two controller seeds were assigned to different hosts with reversed arm order. The game’s own RNG was uncontrolled. These four ordinary originals test runtime feasibility and give descriptive outcomes. Two pairs are too few to estimate a reliable capability difference. Earlier replay-author folds were used to select these actor exports.

[Raw original camera, action, returned-token and terminal records](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-visual-history-two-train-pairs.zip)

## Native Focus and movement

These post-dispatch windows use the physically recorded Stage 1 controller words. Each numerator is the number of Focus-held native ticks; each denominator is the observed exposure. The original human reference covers eight authors. Counts after Letty can include shorter exposure in a game that ended early.

| Original tick range | Eight humans | Current | Wide |
|---|---:|---:|---:|
| 1–1,999 | 30/15,992 | 360/3,998 | 188/3,998 |
| 2,000–3,999 | 5,064/16,000 | 484/3,358 | 600/4,000 |
| 4,000–5,799 | 3,077/14,400 | 48/797 | 152/2,893 |
| After Letty (up to 384 ticks) | 2,179/3,072 | Unavailable | 4/205 |

![Original recorded Focus by Stage 1 tick](native-focus-by-window.png)

The detailed JSON also reports the common exposure of both policies within each seed, true losses by tick 2,000, and directional changes per exact four-tick decision and per adjacent native word.

[Four original camera streams at matched Stage 1 clocks](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-wide-vs-current-native-cameras.mp4). The film samples exact model-camera images every 24 native ticks and plays them at 16 fps.
