# TH07 resolution and temporal history comparison

All four arms used the same camera timestamps, authors, action targets, model parameter count and training sample schedule. One X11 image supplied both resolutions of the same playfield. A CNN and GRU with 868,239 parameters used either one or four real current-frame and difference states. Four states required five contiguous original cameras. The projection audit used 18,756 eligible decisions from eight distinct TRAIN replays. Each fold excluded one whole author at fit time, with separate preliminary four-author and full eight-author reports.

| Original camera and history | Switch-direction NLL | Balanced direction accuracy |
| --- | ---: | ---: |
| 96×112, 1 state | 2.0419 | 12.90% |
| 192×224, 1 state | 2.0410 | 12.79% |
| 96×112, 4 states | 2.0445 | 13.16% |
| 192×224, 4 states | 2.0474 | 13.16% |

Zero of eight authors met both a 5% switch-direction NLL reduction and a two point balanced accuracy gain for any isolated factor comparison. The complete eight-author factorial used 9,600 updates across 32 independent fits and took 337.89 seconds on the RTX 4070. The original native capture took 15.1 minutes across two Gamer lanes. All eight human Stage 1 traces contained zero positive Bomb onset labels.

The results measure action prediction on independently excluded replay authors and limit the evidence for increasing resolution or history on this corpus. Closed-loop survival is measured separately by the original game comparisons.

[Paired author effects](eight-author-summary/factorial-summary.json) · [Comparison figure](eight-author-summary/factorial-author-effects.png) · [Signed original paired camera bank](../th07-dual-resolution-human-train/)
