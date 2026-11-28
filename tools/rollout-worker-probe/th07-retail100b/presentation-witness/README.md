# TH07 display observation and causal camera handoff

`render_watch.c` observes the dedicated TH07 render window and its descendants on the isolated Xvfb display. X RECORD identifies the ordering of framebuffer writes and probe reads. Separate XCB Present notification subscriptions distinguish actual Present-completion events on other backends; this backend used MIT-SHM PutImage. `analyze.py` independently scores the two physical display traces and the original control journal.

`render_fence.c` uses the chosen include directory’s `fence.h` to produce a prospective policy camera. The `absolute` directory reproduces the failed absolute X sequence rule. The `armed` directory adds the registered X-server marker while the original is frozen. Build the latter using X11, Xtst, XCB and XCB Present development headers.

```sh
cc -std=c11 -O2 -Iarmed render_fence.c -o render-fence -lX11 -lXtst -lxcb -lxcb-present -ldl
python armed/score_fence.py RAW_FENCE PRIOR_RAW/reference-words.bin ../guest-fixed-tape/passive-parent result.json
python test_shadow.py RAW_FENCE/fence1
```

**Ordinary TRAIN shadow integration.** The existing actor samples the ordinary camera, chooses its action, records the original guest-monotonic action time and enqueues the ordinary bytes for an independent writer. That writer calls `shadow_camera.take_shadow` with that recorded deadline, an independently validated ordinal for the particular episode, and the registered display calibration digest. The pure reader never waits for a later slot. It stores the ordinary bytes and optional fenced bytes side by side with the same native decision and original action identity. An existing file first confirmed after the original deadline is marked unavailable. Missing or uncertain native states are recorded per decision. Unknown windows and predecessor gaps must stay visible when calculating coverage or building history inputs. The hook was exercised on all 30 actual sealed handoffs and withheld all 30 when given an artificial deadline one nanosecond before their recorded confirmations. The ordinary-game calibration has not been measured.

| Field | Meaning |
|---|---|
| `native_tick`, `target_ordinal`, `calibration_sha256` | Actual decision clock, prospectively chosen display index and calibration identity |
| `ordinary_camera_sha256`, `fenced_camera_sha256` | Digests of two separate 13,824-byte observations, each 10,752 gray playfield bytes plus 3,072 RGB HUD bytes |
| `read_start_ns`, `read_end_ns`, `server_confirmed_ns` | Guest-monotonic timing of the selected read and its X-server order evidence |
| `native_ticks_at_read`, `source_age_ticks`, `source_word`, `source_previous_word` | Original native observation bracket and recorded key state |
| `render_request`, `read_request` | Within-client request counters for this restore; the framebuffer ordinal provides the cross-restore index |
| `action_deadline_guest_monotonic_ns`, `available`, `reason` | Actual ordinary control deadline and whether this camera was already available with a valid bracket |

Retain the first ordinary observation, raw states, actions and endpoints unchanged. A generic ordinary campaign needs a validated first playable arm, game window and native source identity, a calibrated mapping for each recording path, stage-transition handling, and an independent comparison of shadow coverage. Fixed tape alone does not establish ordinary action quality or Stage 2 reach. [Measured display evidence](../../../../results/2026-11-26-original-camera-training/th07-accelerator-presentation-witness/) · [Live handoff evidence](../../../../results/2026-11-26-original-camera-training/th07-armed-display-fence-21769802/)
