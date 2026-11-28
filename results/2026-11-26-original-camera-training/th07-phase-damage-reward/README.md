# TH07 native phase damage reward

The original human Green Spell replay entered Stage 2 with two spares and three Bombs, without a Bomb spend or missed life. In the first 518 ticks of the verified Lingering Cold phase, it removed 241 HP. Two verified policy replays removed 122 and 130 HP over that same exposure. At 571 ticks human damage was 316 HP, versus 191 for the policy still observed then. Native firing occupancy was above 94% for both policy replays. Player and boss alignment and phase vulnerability remain separate hypotheses.

We used 706 independently witnessed positive HP changes from eight of the 21 physically qualified original TRAIN sources. The reward adds 0.25 times the verified fraction of the current phase entry health removed. It credits only verified changes within one actual phase. Timeout resets and unverified intervals contribute no additional reward. The labeled totals are lower bounds on native damage.

Both models use the same 31,270 policy decisions, starting actor, value treatment and optimizer steps. The damage term produces cosine 0.999870 in the full initial actor gradient and 0.999121 on 3,133 decisions within the witnessed boss-progress intervals. An independent shadow evaluation compared the fitted actors on 13,288 original camera decisions. Mean Movement total variation was 0.0493%, or 0.0452% after a verified visible Letty name in 2,049 covered decisions. Both actors are retained for the offline comparison.

[Original human phase reference](../th07-green-spell-letty-phase-reference) · [Actual policy phase failure evidence](../th07-ordinary-letty-phase-replay) · [Reward label roles, phase rows and signed originals](../th07-root-parent-letty-hp-train) · [Matched learner results and checkpoint](report.json)
