# TH07 G1 current-contact detection

Both camera-only detectors exceeded the 0.004 false-request limit in the six-credit held-source comparison. The frozen feature head detected one of 18 contacts and the temporal convolution detected zero. The sole detection was two native ticks after contact, when the character had no Bomb stock. Both models missed all six stocked contacts.

![Current-contact detection and false-request rates](g1-calibration.png)

| Six-original credit-out model | By 8 ticks | By 11 ticks | False requests / verified decisions | False-request probability | Descriptive 95% upper |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen visual features | 1/18 | 1/18 | 40/8,595 | 0.004654 | 0.007523 |
| Local temporal convolution | 0/18 | 0/18 | 38/8,595 | 0.004421 | 0.010010 |

Every contact had a qualified camera pair within eight ticks. On the two untouched transfer originals, seeds 21770631 and 21770632, each model detected zero of six contacts while making five false requests in 3,720 verified decisions. The training and threshold calibration never used these two originals. The transfer used only the signed legacy input actually seen by the original parent. The separately collected alternate packets played no role.

## Fixed-weight check on six corrected original sources

The same heads and thresholds then scored the six independently sealed corrected-worker credits, seeds 21770633 through 21770638. All 9,213 history pairs reproduced the frozen parent's legacy input protocol and had verified current-state labels.

| Corrected-source transfer model | By 8 ticks | By 11 ticks | False requests / verified decisions | False-request probability | Descriptive 95% upper |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen visual features | 1/18 | 1/18 | 14/9,213 | 0.001520 | 0.002006 |
| Local temporal convolution | 0/18 | 0/18 | 9/9,213 | 0.000977 | 0.002040 |

The single detection was three native ticks after contact, again with zero Bomb stock. The separate native stock audit records zero detections on all nine stocked events across the three evaluations. Both corrected-source models met the observed false-request budget and still missed almost every physical contact. No model advanced to native action testing.

## Inputs, labels, and thresholds

Inputs are the physical legacy grayscale frame at decision tick `t` and its exact predecessor `t−4`. The frozen feature arm uses their original current-and-absolute-difference representation. The local temporal arm receives both gray frames with the earlier frame first. Neither model uses game state, stock, time, previous actions or future frames as inputs. The recorded parent's action log-probabilities and critic value were re-forwarded on each original trace to certify the legacy input.

Ground truth comes from an independently witnessed 0→2 native contact transition and an exact current tick with the positive countdown still active. The six primary credits have 70 positive decisions. The additional 72 cameras at state 2 with a zero countdown are known expired-window negatives. The frozen feature and convolution heads made three and two false requests in those expired intervals. One first camera per original lacked a predecessor and was excluded. All remaining primary and two-credit transfer labels were observed. The scorer preserves any unresolved native truth outside training and threshold fitting.

Each primary credit is evaluated by a head trained on the other five. Its false-request threshold is fitted only to their inner out-of-credit scores. Fixed all-six heads and thresholds evaluate the transfer cohorts. False-request probability counts requests on verified negative rows divided by all verified decision rows. The upper interval reflects a descriptive original-credit bootstrap. The observed delay is the camera's native tick offset and does not include prospective implementation inference or delivery latency. This is a current-state detector. The separate [future-contact risk fit](../th07-direct-contact-risk-expanded/) estimates a different outcome.

## Reproduce

Use the frozen parent, verified raw ZIPs, and signed labels from the [direct contact studies](../th07-ordinary-contact-expansion/) and the [two-original timing cohort](../th07-ordinary-contact-ack-pilot/). The reports preserve source and checkpoint bytes and all optimization traces. The detector artifact contains only the two heads and their thresholds. Gameplay was never connected to either output.

```powershell
$r = 'results/2026-11-26-original-camera-training'
python -m scripts.fit_th07_current_contact --device cuda --parent "$r/chained-six-game-ppo/policy/policy.ts" --pilot $pilotSources --expansion $expansionSources --transfer $legacyTransferSources --output $result
```

The corrected transfer command is `scripts.score_th07_current_contact_transfer`. Pass the six-original artifact and fit report with their verified hashes, plus both corrected banks and their registration and summary hashes recorded in the [transfer report](corrected-six-transfer.json). The scorer requalifies all six corrected sources before scoring any output.

[Frozen protocol](protocol.json) · [Complete original-level fit](fit.json) · [GPU training log](training.log) · [Diagnostic weights](detector-diagnostic.pt) · [Native event stock audit](event-stock-audit.json)
