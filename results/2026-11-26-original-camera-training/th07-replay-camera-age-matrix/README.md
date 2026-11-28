# TH07 camera age and movement prediction

Eight human replay authors supplied 357 comparable decisions from the early and middle portions of Normal Stage 1. Movement NLL was **1.332 with matching training and evaluation cameras** and **1.510 across camera modes**, a 13.4% increase. All eight author folds had higher NLL across modes. The descriptive author bootstrap interval for the difference was +0.096 to +0.265 nats. The folds share training authors, so the interval describes this cohort rather than independent replications of the fitting procedure.

![Movement prediction matrix and per-author differences](movement-age-matrix.png)

| Training camera | Evaluate legacy | Evaluate age 1 | Evaluate age 2 |
| --- | ---: | ---: | ---: |
| Legacy | **1.175** | 1.178 | 1.977 |
| Age 1 | 1.183 | **1.185** | 1.983 |
| Age 2 | 1.368 | 1.370 | **1.635** |
| Frozen original policy | 1.050 | 1.053 | 1.465 |

The legacy and age-1 input tensors were byte-identical on 305 of 357 common decisions. The age-2 tensors differed from both on all 357 decisions. In the separate legacy versus age-1 comparison with 377 common decisions, matched and crossed NLL were 1.1968 and 1.1966. In the age-1 versus age-2 comparison with 357 common decisions, they were 1.4100 and 1.6764. Every same-camera movement fit was worse than the frozen original policy on its own evaluation input. This diagnostic produced no gameplay checkpoint.

All 357 Focus targets were unfocused. The fitted Focus NLL approached zero by predicting that single label. The camera-age effect on Focus transitions remains unmeasured.

## What qualified

- The preselected windows covered original ticks 132–248 and 2196–2312. We observed 362 histories with all three raw camera modes and actual four-word native input. Five histories lacked the frozen author bank's prior exact target qualification. The scored set contains 188 early and 169 middle histories.
- Every camera mode used the actual frames at the named target and its exact four-tick predecessor, projected to the policy's grayscale and absolute-difference tensor. Both image publication deadlines were enforced. Read age is the original tick bracket around a physical camera read. The game's internal rendering age remains unknown.
- Age 0 qualified on 15 isolated target frames across 480 scheduled targets and on zero complete histories. The fit therefore has three regimes. The signed report retains next-input-only evidence as a separate availability diagnostic.
- Original replay identities, author assignments, stored camera and input witnesses, and sample masks were checked independently against the [producer's registration and physical archives](../th07-human-replay-display-age-seven/README.md). One source replay per author contributes to a given window. Green Spell's two disjoint windows were captured in two separately registered passes. The other authors each supplied both windows during one pass.

## Reproduce

[The full result](eight-author-matrix.json) includes target and predecessor availability, class counts, author-level cells, frozen policy NLL, initial and final residual-fit loss, and pair-specific sensitivity panels. [The cohort manifest](eight-author-cohort.json) associates the exact frozen author banks, case registrations, original archives and receipt digests.

For each training camera, the scorer fits the same linear movement and Focus residuals on the frozen 128-dimensional visual representation. The movement and Focus cross-entropies are equally weighted, original authors are weighted equally, and the residual weight penalty is fixed at 0.03. Each fold holds out all decisions from one author and evaluates that author's exact same target set in all three camera modes. The camera study uses eight already enrolled TRAIN authors and keeps the project's held-out authors outside the study.

Place the physical sources and verified author bank files at the manifest's workspace-relative paths. The [archive index](../th07-human-replay-display-age-seven/release-index.json) provides the replay capture downloads. The manifest's relative paths are based on its workspace study directory.

```powershell
$study = '../../outputs/touhou-vision-261126/th07-replay-camera-age-matrix'
python -m scripts.diagnose_th07_replay_camera_age "$study/eight-author-cohort.json" --manifest-sha256 a7c7dc7bc63e431f8bc9f60f0796ca5e146097accec9f81018f1f2f15679ed76 --parent ../th07-retail-census/parent-a6e1.ts --output "$study/reproduced.json"
python -m scripts.plot_th07_replay_camera_age "$study/reproduced.json" "$study/reproduced.png"
```
