# TH07 high-fidelity replay contact detection

At the frozen low-false-request threshold, native RGB with a one-tick history detected **1 of 9** physical contacts by both +8 and +10 native ticks. The request came at +4 ticks in credit 21770622 with zero Bomb stock. The other five camera views detected zero contacts by either deadline. All six views missed all four contacts with Bomb stock. This was an exploratory replay fit and no head advanced to gameplay.

![Matched camera view ranking, early detection and false requests](rgb-ladder.png)

| Camera view and past-frame lag | Credit-macro AUROC | AUROC vs state-0 negatives | Detected by +8 / +10 ticks | False requests / 208 sampled decisions | False requests / 106 planned background negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low grayscale, 4 ticks | 0.565 | 0.549 | 0/9 / 0/9 | 6 | 6 |
| Low grayscale, 1 tick | 0.588 | 0.534 | 0/9 / 0/9 | 15 | 11 |
| Native grayscale, 4 ticks | 0.622 | 0.616 | 0/9 / 0/9 | 2 | 0 |
| Native grayscale, 1 tick | 0.542 | 0.549 | 0/9 / 0/9 | 0 | 0 |
| Native RGB, 4 ticks | 0.512 | 0.506 | 0/9 / 0/9 | 1 | 1 |
| Native RGB, 1 tick | 0.568 | 0.593 | 1/9 / 1/9 | 0 | 0 |

Native RGB at one-tick lag ranked the frames with AUROC 0.568 and a descriptive whole-credit bootstrap interval of 0.453–0.633. Native grayscale at four-tick lag had the highest point AUROC, 0.622 with interval 0.457–0.807. It still detected no timely events at the calibrated threshold. A zero false count in 208 sampled decisions has a 1.81% upper Wilson reference under an independent-decision assumption. The reference cannot account for temporal dependence or targeted contact capture. The 175 known negative rows and three independent originals cannot establish the 0.4% full-game false-request requirement.

## Evidence and match

The experiment used original Normal Reimu A credits 21770621, 21770622 and 21770626. The high-fidelity images were independently verified physical playback captures of their original TRAIN replays. Official input words, native state and stock, same-clock camera brackets and decompressed RGB hashes were checked again before fitting. Window measurements did not establish the game's internal render-submission timestamp. [Original source artifact ledger](../th07-true-color-contact-replay/)

The independent check keeps only jointly unique native rows for calibration. It agrees with the producer's field-wise calibration on a one-tick input-word offset and zero state offset, and preserves both denominators in the audit.

The same 208 decisions at four-tick cadence were presented to all six models. A decision needs actual RGB at its native tick and at both exact preceding clocks, one and four ticks earlier. The six views change the crop resolution, grayscale or RGB representation, and the observed past-frame lag. The action decision grid stays fixed. Missing frames and missing predecessors remain excluded from all views. All nine witnessed events had eligible exact images under both deadlines. Actionable positive labels cover the verified 0→2 transition and subsequent state-2 ticks with a positive original response countdown. Four-tick low grayscale here is a transform of the qualified playback packet.

All heads use the same 3,909 parameters. Grayscale repeats across the three input channels. No head sees native stock, coordinates, clock, state, or recorded actions. Each fold fits its head on two originals, calibrates the false-request threshold from their inner leave-credit-out scores and evaluates the third. The two fixed control centers in the invulnerable state stay enrolled. The 130 true state-0 negatives give a separate risk-set sensitivity check.

## Reproduce

Assemble the three release archives and their verified/custody sidecars from the [original RGB measurement](../th07-true-color-contact-replay/). The pre-playback source records come from the [first ordinary TRAIN originals](../th07-ordinary-contact-train/) and [four-original contact expansion](../th07-ordinary-contact-expansion/). Each source entry to `scripts.fit_th07_contact_rgb_ladder` supplies the assembled directory, verified file SHA-256, source-custody SHA-256 and original seed. The exact entries are in [source-audit.json](source-audit.json). Use `--device cuda` and the corresponding original folders through `--pilot` and `--expansion`. This fit took 38.5 s on the local RTX 4070, including independent source verification.

[Per-fold predictions and optimization history](report.json) · [Frozen protocol](protocol.json) · [GPU run log](training.log) · [Offline diagnostic weights](view-diagnostic.pt)
