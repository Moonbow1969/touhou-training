# Original TH07 boss health labels

Each official replay is enrolled by the SHA-256 of its TRAIN source transfer and strict camera parent. The physical observer samples an unmodified Normal Reimu A replay on TH07 1.00b. It reads the instance pointer, boss phase, life, maximum life, callback parameters and native attack timer twice, enclosed by two matching original playback state reads. The original application receives only the menu keys required to open its replay. Native policy actions remain those recorded in the official file.

To repeat the source-only join on the release package, extract the eight-source archive, then run the following inside the checkout. Pass the selected case and its archived ordinary-game inputs. The function returns a JSON-compatible object without changing either folder.

```sh
python tools/rollout-worker-probe/th07-retail100b/phase-health-labels/hp_labels.py /unpacked/21770623 /unpacked/21770623/ordinary /tmp/21770623-events.json
python tools/rollout-worker-probe/th07-retail100b/phase-health-labels/test_hp_clock.py
```

The source is credited only for contiguous positive HP changes with an exact current/previous input match to the original recording at tick minus one, and a same-tick match on score, spares, Bombs, misses, cumulative Bombs, player position/state/countdown. The two native samples must identify the same boss instance, phase, full health scale and life/timer callback. The independently measured enemy attack clock must advance one tick below its deadline. The label excludes missing samples, boss helper subroutines without the explicit recognized signature, transitions into the life callback threshold and zero-HP boundaries. For each phase, the denominator is its first accepted native HP sample, which may precede the first qualified health change by many ticks.

The original executable at 0x41ffe1–0x41ffef compares enemy age at +0x2bcc against the timer deadline at +0x2edc. The global timer at 0x12fe0e8 belongs to the spell-capture bonus calculation. At 0x4176f8–0x41770c its update requires both an active spell and capture eligibility. The primary check allows this secondary timer to remain frozen only while both bracketing samples explicitly report capture eligibility zero and the enemy timer advances normally. The sensitivity file requires both timers to advance. Both versions use identical captured originals.

Each case retains the raw playback source archive, sealed native and policy inputs, per-tick qualified HP events, and either reason counts or missing times for unobserved intervals. Zero reports no admitted drops. Source phase gaps cannot establish an absence of damage. The callable `join_phase_hp(capture, original, require_bonus_clock=False)` returns the exact per-seed input expected by the independent reward mapper.
