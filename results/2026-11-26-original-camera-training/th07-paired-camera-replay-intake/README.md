# 261128 TH07 same-pass replay camera comparison

The tested ordinal fence made the frozen parent's movement predictions less likely on **all eight** signed TRAIN authors. Author-average movement NLL increased from **.659 to 1.307**, a **98.2% increase**. Focus NLL increased from **.519 to .540**, or **4.1%**. Zero authors passed the preregistered **2% movement NLL decrease**, against a gate of at least six. These values cover matched early Stage 1 replay decisions.

![Movement and Focus loss on shared original replay targets](eight-author-nll.png)

The captures were engineering measurements of eight replays already assigned TRAIN. They share the actual replay pass, original target tick and decoded next-input label. The comparison changes rendered camera selection and uses each mode's own true adjacent predecessor. A raw source age of one or two updates was verified for all 238 available ordinal-fenced readings. Historical camera pixels serve as archival evidence, while the frozen historical replay index supplies the labels.

Of 240 scheduled targets, 238 had both original cameras. Missing captures at GuppyForce t144 and Sitha t200 also remove their following history pairs. Excluding the first target in each replay leaves 228 real contexts. The historical signed label index lacks SpanishInquiry t140, t144, t188 and t192, leaving **224 scored contexts**. Each author has equal weight in the macro. [All clocks, exclusions, and NLL values](eight-author-final.json) · [Original native evidence and release digests](../th07-human-replay-display-shadow-seven/README.md).

## Independent ordinary Game Start gate

Original 21770601 supplied **30/30** published before-command camera pairs. The 96×112 grayscale bytes differed in **2/30**, so the prevalence estimate and all-deadline bounds are both **6.67%**. The preset ordinary gate was **10%**. With actual adjacent history, **0/29** Movement argmax choices and **0/29** Focus argmax choices changed. One unavailable predecessor makes the all-deadline argmax bounds **0–3.33%** for each head. This gate uses a live ordinary original, independently of the replay wave. [Native Gate source](../th07-ordinary-shadow-21770601/README.md) · [Independent grayscale and head reconciliation](ordinary-21770601.json).

## Intake and reproduction

The assessor pins the two author-bank indexes, the new physical roster and its released per-author native capture proofs. The native recording cursor, presentation ordinal, original monotonic clocks and input readback bind each selected frame. The file publication certificate must predate the original send deadline in ordinary play and the independently witnessed last decision tick before the next native input in playback. It checks the actual per-source frame and timing bytes and records missing targets or exact predecessors. The archived fixed-tape smoke established the paired model-input path with 28 engineering contexts. The historical smoke came before the current publication-certificate format and contributes zero gate rows. [Smoke receipt](engineering-smoke.json) · [Intake and ordinary scoring code](../../../scripts/score_th07_paired_camera.py) · [Eight-author aggregate entry point](../../../scripts/report_th07_paired_replay_diagnostics.py) · [Figure source](../../../scripts/plot_th07_paired_camera.py).

```bash
python -m scripts.report_th07_paired_replay_diagnostics "$WAVE" "$GREEN" "$PARENT_TS" "$OUT" \
  --wave-sha256 37ecd19232dff8aaa74f7ae084c1d5a0c53709e551a0ee0675e6ad4401fc1cbf \
  --green-registration-sha256 ea35b39c2cdb7d053bdf149457923f331a8a66645ce5fc33fe835fb5a50332c2 \
  --acquisition-proof-sha256 39b498164b149e48d457919ef63aa9ae5c9ef3165de2742704ff56a6508f44fe \
  --base-bank "$BASE_INDEX_DIR" "$BASE_NATIVE_ARCHIVE_DIR" \
  --second-bank "$WAVE2_INDEX_DIR" "$WAVE2_NATIVE_ARCHIVE_DIR"
```

For a future frozen normalized cohort, `score_th07_paired_camera` expects schema `th07-paired-camera-train-v1`, a parent/game SHA, author-bank roots and hashes, and eight `replay_cases` with signed role TRAIN. Case registrations and seals pin `calibration.json`, `decisions.ndjson`, `ordinary-camera.bin`, `fenced-slots.bin`, and `native-words.npy`. The chronology provides every original decision and its preinput deadline, exact native words, raw image references, read bracket and optional slot publication time. The ordinal calibration supplies the registered tick-to-ordinal mapping. NDJSON rows retain unavailable states explicitly. The optional `--focus-folds` applies the existing Focus solver separately to each camera mode with identical author splits and matched labels. Its frozen early and later label requirements apply. This engineering wave ends at t248, so it supplies an early-window score.
