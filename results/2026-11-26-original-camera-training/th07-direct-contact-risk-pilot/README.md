# Pilot fit for directly observed TH07 contact risk

Two independently initialized original Normal Reimu A TRAIN credits supplied 1,678 vulnerable camera contexts with complete 32- and 64-tick direct-contact labels. The original game recorded six exact state-0 to state-2 collision onsets. The held-source comparison trains on one credit and scores the other. All four models use the same labels.

| Source-macro log loss | 32 native ticks | 64 native ticks |
|---|---:|---:|
| Intercept | 0.1104 | 0.2000 |
| Clock and stock | 0.2616 | 0.5293 |
| Frozen camera features | 0.1216 | 0.2262 |
| Clock, stock and frozen camera features | 0.1257 | 0.2339 |

The camera readout trailed the intercept on both horizons in this two-credit pilot. The two conditional prediction intervals preserve cumulative risk ordering. The fit took 16.9 CPU wall seconds. The four additional original assignments are registered in the [direct-contact expansion](../th07-ordinary-contact-expansion/).

[Frozen protocol](protocol.json) · [Per-source fit and optimization history](fit.json) · [Training log](training.log) · [Diagnostic head checkpoint](contact-risk-fit.pt) · [Follow-up on six original sources](../th07-direct-contact-risk-expanded/)
