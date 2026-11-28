# Does better player localization improve action imitation?

A local receptive-field model was trained on 11,054 signed ordinary training frames from 14 independent credits. It uses the same grayscale current frame and four-tick absolute difference as the original actor. On held training origins, it localized 63.7% of all tested frames within 12 native pixels. Errors included large misses. Macro radial RMSE was 110.97 pixels overall and 139.29 in the later route. In the first 384 ticks after the visible Letty name, 91.0% of predictions were within 12 pixels and macro RMSE was 32.88 on 585 eligible frames from seven credits. These are offline perception results.

To test whether exact player position helps the action policy at all, we trained three otherwise identical residual policies on 18,756 signed human camera/action pairs from eight Normal Reimu A replay authors. Each matched fit holds out one complete replay author. Position features are either zeroed, the exact native player position, or shuffled within the same replay and a 256-tick time band.

| Movement negative log-likelihood per equal-weight author | Camera | Camera and exact XY | Camera and shuffled XY |
| --- | ---: | ---: | ---: |
| Entire measured first stage | 1.16331 | 1.16361 | 1.16363 |
| At or beyond native tick 4000 | 1.05913 | 1.05975 | 1.05961 |

Exact XY does not improve these held movement labels. The native position oracle was a diagnostic input only. The result motivates testing visual features that describe bullets, enemies and the observed target, separately from stand-alone player coordinates.

[Ground-truth position SFT, all arms](oracle-sft/report.json) · [Dense camera location model](dense-gray/report.json) · [Validated scene alignment and RGB ablation](../th07-visual-localization-audit) · [Separate movement dynamics model](../th07-navigation-auxiliary)
