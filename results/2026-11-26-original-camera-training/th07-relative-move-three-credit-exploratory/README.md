# TH07 three-credit route value check

Three distinct original Normal Reimu A credits supplied 54 exact direction and continuation-stream outcomes and six observed free-parent outcomes. Each of three fits holds out an entire credit and runs 180 optimizer steps on the others. The learned pose initialization comes from six earlier credits and has no overlap with these training or test credits. All three held anchors are at exact native tick 2200. The added credit contributes three measured contacts and zero new strong concordance contrasts because the affected directions disagree across random streams.

| Held credit | Value gain against parent with same 16-tick commitment | Candidate minus observed free parent |
|---|---:|---:|
| 21772121 | +4.46 ticks | −21.60 ticks |
| 21772125 | −11.22 ticks | +10.66 ticks |
| 21772135 | −0.69 ticks | −8.91 ticks |
| Credit mean | −2.48 ticks | −6.62 ticks |

The 95% credit-bootstrap interval for the same-commitment mean is [−11.22, +4.46]. The shorter H64 contrast is −0.033 ticks. The learned rank advantage of 0.317 over the clock-by-pose prior is based on 23 strong pairs in two credits. It falls below the one-sided conditional permutation threshold. Treat the metrics as exploratory. The initial eight-credit gate and full original-game comparisons come later. The saved checkpoints are held-fold research weights. GPU training and verification took 7.72 s.

![Whole-credit supported values and optimization curves](three-credit-gains.png)

[Physical admission](admission.json) · [Out-of-credit metrics and controls](report.json) · [Native label quality](native-quality.json) · [Training output](run.log)
