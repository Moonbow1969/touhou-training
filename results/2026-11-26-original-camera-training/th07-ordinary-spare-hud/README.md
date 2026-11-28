# TH07 stock from the original RGB HUD

The frozen practice visual decoder read the original Bomb count correctly on 6,015 of 6,053 deadline-certified ordinary Normal Game Start camera packets. It reported Bomb availability on 11 of 3,180 empty packets and missed availability on 5 of 2,873 stocked packets. It read the exact spare count on 74.57% and missed every native one-spare class across these four credits.

We used only these four original credits to train a separate small spare classifier for 18 epochs, holding the original Bomb branch fixed. On four different ordinary original credits, the exact spare count improved from 65.98% to **99.92%** (6,341/6,346). Exact Bomb count was **99.48%** on the same cameras under the unchanged Bomb classifier. Each submitted RGB crop is hash-matched to an independently verified passive read receipt. The labels are native stocks at capture time.

No gameplay inputs were controlled by either classifier. Evaluation counts are camera decisions from four entire independent original credits and share scene, layout and character. Stock accuracy does not imply that the picture exposes an actionable deathbomb window.

[First four original credits](../th07-ordinary-contact-fast-read-pilot) · [Additional original credits](../th07-ordinary-contact-fast-read-extension) · [Exact validation](validation.json) · [Optimizer log](learner.log)
