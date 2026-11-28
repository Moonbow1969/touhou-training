# TH07 factorized policy movement transitions

The factorized movement and Focus fit leaves the opening's excess direction changes almost intact. The independently consumed parent inputs change direction in 2,296 of 2,970 four-tick pairs. Human authors change in 872 of 3,820 pairs. Their neutral occupancy is close to the candidate's during these fixed opening clocks.

| Source | Before tick 2000 switch | Before tick 2000 neutral | First 384 ticks from visible Letty switch | First 384 ticks from visible Letty neutral | First 384 ticks from visible Letty Focus |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen parent probabilities | 76.26% | 35.54% | 69.19% | 45.63% | 95.47% |
| Factorized probabilities | 75.89% | 33.23% | 68.75% | 45.08% | 89.42% |
| Original consumed parent input | 77.31% | 35.66% | 75.79% | 43.16% | 97.89% |
| Original consumed human input | 22.83% | 34.53% | 20.16% | 72.40% | 70.91% |

Six TRAIN game starts contributed 7,784 exact consecutive policy pairs. One game start, seed 21770603, had three consecutive calibrated Letty name witnesses starting at native tick 6048 and contributed 95 aligned post-glyph pairs. Eight TRAIN replay authors provided 20,185 native four-tick pairs and 739 aligned post-glyph pairs. Glyph entry aligns the visible encounter and permits different stocks and game states. These metrics do not estimate improvement in a live game.

Each model switch probability is one minus the dot product of consecutive movement distributions. This is the switch probability for independent samples on the recorded parent cameras. Physical human and parent rates use the independently consumed first word in each four-tick window. The appendix also reports the stricter subset with a constant native direction across both four-word windows. Focus estimates are separate from Bomb commands and stock use. Only observed original clock runs contribute to the duration analysis.

The opening's one-step run hazard was 89.2% after a four-tick moving run and 80.6% after a four-tick neutral run for the physically recorded parent. The corresponding human hazards were 32.2% and 33.9%. Differences in both transition directions explain why the opening neutral occupancy can match while actions switch much too frequently.

The [prior original persistence pilot](../th07-stage1-movement-persistence-native/README.md) reduced native adjacent-tick switching to 3.1% from 18.4%. It also reduced moving time to 36.2% from 63.2%, compared with 60.2% in the prior human reference. Median neutral dwell grew from 4 to 44 native ticks and the pilot recorded no Stage 2 arrivals. That comparison uses adjacent native ticks and a separate cohort. The four-tick rates above are reported on their own denominator.

An asymmetric learned dwell model can address the excess switching and preserve the opening movement budget by fitting neutral initiation, return to neutral, and turns separately. The original detector indicates that late neutral occupancy is different again. Any follow-up needs author-held-out tests of both run calibration and duty cycle.

[Exact diagnostic](factorized-dwell.json), [factorized checkpoint receipt](../th07-joint-control-sft/), and [original TRAIN camera sources](../th07-ordinary-shadow-phase-wave/).
