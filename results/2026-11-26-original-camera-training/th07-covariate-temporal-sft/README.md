# Gray temporal imitation under domain weighting

18,014 signed expert rows from eight authors and 10,741 gray rows from seven complete original Stage 1 credits supplied the two domains. A whole human author and a live game were held out together. The live source for the eighth fold was also tested in the first fold.

The registered wide-history criterion passed for **0/8** authors (required at least 6). Minimum training effective-sample fraction was **23.9%** (required 20%). The gate outcome was **False**.

| Held author | Quartile rows | Uniform joint NLL | Weighted joint NLL | Reduction | ESS / training rows |
|---|---:|---:|---:|---:|---:|
| Green Spell | 511 | 1.2802 | 1.2486 | +2.47% | 27.7% |
| lipers | 589 | 1.5239 | 1.5517 | -1.83% | 26.2% |
| STL | 544 | 1.3942 | 1.4993 | -7.54% | 27.2% |
| SEO | 545 | 1.2908 | 1.3589 | -5.27% | 26.9% |
| Talaysen | 603 | 1.4130 | 1.4870 | -5.24% | 27.7% |
| SpanishInquiry | 544 | 1.6313 | 1.6845 | -3.26% | 23.9% |
| Sitha | 548 | 1.7244 | 1.6853 | +2.27% | 25.9% |
| GuppyForce | 623 | 1.5022 | 1.4979 | +0.29% | 26.4% |

| Wide history, equal author weight | Uniform movement | Weighted movement | Uniform Focus | Weighted Focus |
|---|---:|---:|---:|---:|
| all | 1.1462 | 1.1760 | 0.1163 | 0.1247 |
| most_agent_quartile | 1.3269 | 1.3630 | 0.1431 | 0.1386 |
| late | 1.0388 | 1.0665 | 0.1289 | 0.1396 |
| common_clock_early | 1.3285 | 1.3620 | 0.0940 | 0.0981 |

Held-domain AUC was 0.901 from the gray features and 0.701 from native tick alone. Even within shared 256-tick bins below tick 4000 the gray AUC was 0.920. Age alignment has a separate three-source, 208-window official replay control. Mean gray MAE was 0.634/255 at the same native tick, 4.287 one tick earlier and 4.434 one tick later. All 208 comparisons contained at least one differing pixel. The discriminator can learn both occupancy and source-rendering differences.

The frozen encoder used grayscale pixels and absolute four-native-tick differences. Class probability assumed equal domain priors. The SFT loss used held-out-source density odds clipped to [0.1, 10], normalized by their training mean. Both weighting arms saw identical examples, seeds and update counts. Raw RGB, native coordinates and agent actions never entered these fits. Human expert labels supplied Movement and Focus only. Ordinary-game performance remains unmeasured for these experimental residuals.
