# 261128 TH07 contact-timed sensitivity at ten original TRAIN states

One separately enrolled contact-timed original, 21769902, extends the frozen nine-original cohort to **ten originals and 90 physical directions**. The history model ranked safe–miss directions **52.6%**, compared with **50.9%** for the adjacent model and **60.3%** for the direction-only prior. History minus adjacent was **+1.65 percentage points**, with a nine-source descriptive 95% interval of **−10.05 to +11.79 points**. The direction-only model retained the best H64 ranking and probability errors.

| Cohort | Adjacent H64 pair rank | History H64 pair rank | Direction-only H64 pair rank |
| --- | ---: | ---: | ---: |
| Prior nine-original cutoff | .516 | .468 | .615 |
| Nine originals plus contact 21769902 | .509 | .526 | .603 |

![Matched history and direction-risk measures after adding the first verified contact-timed original](history-with-contact-21769902.png)

The new intervention occurred at native t1076, **35 updates before the first witnessed contact latch at t1111**. The first committed miss followed at t1126. Nine directions and the duplicate neutral verified against the original native recording. Six directions reached H64 without a miss and five reached H160. The contact witness binds the first latch and its later committed miss, with direct native player state left unknown. The frozen prior nine originals retain their own miss-counter timing. [Contact proof and original capture](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-direction-train-21769902.zip).

The same H64 predictions ranked the actual H160 outcomes at **.472** for adjacent, **.552** for history, and **.528** for the direction prior. The ten-original dataset had 51 misses within 64 and 59 by 160. The score on the single contact-timed source left out was .667 adjacent, .778 history and .500 prior. This describes an individual regime transition within the original TRAIN corpus. [H160 and per-original proof](horizon-with-contact-21769902.json) · [History fit](history-with-contact-21769902.json) · [Rolling adjacent and prior fit](rolling-fit-with-contact-21769902.json).

The 4/12/28 lag settings, visual dimension and source-group split are unchanged from the earlier fixed recipe. Run `scripts.diagnose_th07_direction_history` and `scripts.train_th07_direction_safety` on the included cohort with manifest SHA `1560fb138eb1fefbedba17dcb14389052f11357ad51283c18f13ad1c8c732831` and the original parent checkpoint. The contact verifier additionally pins the registered first-contact source, original archive and raw stage-slot words. [Ten-original cohort](cohort-with-contact-21769902.json) · [Earlier nine-original report](../th07-direction-image-history/README.md).
