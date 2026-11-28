# TH07 asymmetric movement dwell

An asymmetric movement head fit 20,185 authenticated decisions from eight TH07 Normal Reimu A Stage 1 replay authors. It improved held-out-author movement likelihood in all eight folds. With its own sampled history, it still turned more often than the human authors and had higher mean opening calibration error than the matched scalar hold model. The exported checkpoint is an offline research artifact.

![Held-out movement likelihood and own-history calibration](diagnostic.png)

| Author-macro result | Frozen parent | Same-data scalar hold | Asymmetric dwell | Human |
| --- | ---: | ---: | ---: | ---: |
| Whole Stage 1 teacher-forced movement NLL | 1.223 | 0.981 | 0.913 | |
| Opening sampled switch | 60.59% | 33.73% | 36.26% | 22.94% |
| Opening sampled neutral occupancy | 36.75% | 40.00% | 33.04% | 34.44% |
| Opening absolute switch error averaged over authors | 37.66 pp | 11.31 pp | 13.32 pp | |
| Opening absolute neutral occupancy error averaged over authors | 5.96 pp | 6.38 pp | 8.39 pp | |

The author-macro NLL improvement relative to the scalar fit was 0.068 nats, or 6.9%. The descriptive paired author bootstrap range was 0.053 to 0.085 nats. Folds share training authors. In the first 384 ticks from a verified Letty glyph, asymmetric sampled switch and neutral rates were 26.69% and 64.92%. The scalar fit yielded 26.60% and 71.72%. The human authors recorded 20.30% and 72.51%.

## Shadow on original parent cameras

| Opening model on 2,970 exact pairs | Sampled switch | Sampled neutral |
| --- | ---: | ---: |
| Frozen parent | 76.68% | 35.38% |
| Same-data scalar | 46.21% | 41.68% |
| Archived scalar from the original pilot | 20.88% | 49.40% |
| Asymmetric dwell | 42.08% | 36.81% |
| Actually consumed parent inputs | 77.31% | 35.66% |

The asymmetric head maintained the opening movement budget on recorded original parent cameras and still switched nearly twice as often as the human authors. One original credit reached the verified Letty glyph and supplied 95 post-glyph pairs. Asymmetric sampled switch and neutral were 32.11% and 41.32% there. Human phase-aligned rates were 20.16% and 72.40% over 739 pairs, with different game states and stock levels in the recorded originals.

## Model and validation

Both heads use the frozen visual representation and previous direction. The asymmetric head also uses the elapsed duration of the same sampled direction. It learns separate probability masses for continuing, starting a move, returning to neutral, and turning to another moving direction. It learns the distribution across feasible alternate directions and normalizes the final nine outputs. Focus, Shoot, Bomb, and critic outputs were verified bit-identical on original imagery.

Each fold trained on seven authors and tested on the eighth. Teacher-forced likelihood uses the previous captured original direction and authentic native input history. Own-history evaluation uses each policy's sampled direction and run duration, eight common random streams, and neutral initialization at gaps in fixed recorded camera sequences. It does not alter the replay or record new input. Original camera clocks locate the opening and visible-Letty analysis windows without entering either policy. Both fitted heads used the same teacher-forced likelihood and transition mass calibration objective.

The first offline export failed critic parity because the original critic has a separate branch. The corrected export invokes that original critic on the same native encoder output. The first timing and optimization log is retained alongside the qualified rerun.

## Reproduce

Use the [frozen parent](../chained-six-game-ppo/policy/policy.ts) and [archived scalar actor](../th07-stage1-movement-persistence/eight-author-calibrated/policy.ts). The original replay banks are distributed with [their first](../th07-retail-original-humans/) and [second](../th07-retail-human-wave2/) signed indexes. The physical parent shadows ship with the [six original TRAIN credits](../th07-ordinary-shadow-phase-wave/README.md).

Place the [verified feature cache](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-normal-stage1-train-frozen-features-a6e1.pt) under the name `frozen-train-features.pt` alongside `feature-provenance.json` from the [joint control study](../th07-joint-control-sft/). The verifier reloads both authentic replay banks to check every cached native clock and action.

```powershell
$results = 'results/2026-11-26-original-camera-training'
python -m scripts.train_th07_asymmetric_dwell --wave <assembled-original-wave> --parent "$results/chained-six-game-ppo/policy/policy.ts" --archived-scalar "$results/th07-stage1-movement-persistence/eight-author-calibrated/policy.ts" --audit "$results/th07-factorized-dwell/factorized-dwell.json" --features <cache-and-receipt> --bank "$results/th07-retail-original-humans" --bank-archive <first-bank-archives> --second-bank <second-bank-index-and-archives> --output <new-result-directory>
python -m scripts.plot_th07_asymmetric_dwell <new-result-directory>/report.json <new-result-directory>/diagnostic.png
```

## Files

- [Protocol and source digests](protocol.json)
- [Per-author results, own-history shadow and export parity](report.json)
- [Qualified full run log](training.log) and [first export failure log](first-export-failure.log)
- [Offline TorchScript artifact](policy-shadow.ts), SHA-256 `846399eac4abf56bf56791c4d15c23173aa02eb02779c54207522277f649903d`
- [Original factorized dwell diagnostic](../th07-factorized-dwell/README.md)
- [Prior online persistence controls](../th07-stage1-movement-persistence-native/README.md)
