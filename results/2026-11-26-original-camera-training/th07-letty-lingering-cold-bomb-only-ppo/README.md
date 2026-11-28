# TH07 Normal Letty Bomb-only PPO

The fit used 16 signed TRAIN-only Lingering Cold entries from the original game. The actor objective admitted 10,659 decisions with an exact native control window and positive Bomb inventory. The critic used all 17,675 decisions. Inventory is a training filter. The released policy receives two RGB camera crops, including the visible HUD. The policy learns its own Bomb input.

The perceptual encoders and movement, Focus, and Shoot logits were held fixed. Corresponding logits were checked for bitwise equality on the same batch partition after each epoch. The Bomb and value residuals received 555 optimizer updates on the RTX 4070. The final Bomb KL was 0.002018 and the mean Bomb probability on the admitted TRAIN decisions increased from 1.8419% to 2.6727%. The reward used native phase progress and terminal life utility. The fit applied no generic cost for spending a Bomb.

The first admission check compared logits from different batch partitions and rejected the update. The retry matched the partitions without changing the data or objective. Both learner logs and the first admission protocol are retained.

See [the paired native evaluation](../th07-letty-lingering-cold-bomb-only-held/) for the independently scored effect of the released checkpoint.
