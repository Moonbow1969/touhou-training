# Replay a sealed TH07 word tape inside the guest

The bounded comparison starts at the verified native tick 128 and ends at tick 248. It measures the original recording, camera, and input timing for 30 consecutive four-tick decisions. One fresh guest was built before its single snapshot. The original practice start, native record cursor and previously qualified stop/release gates apply to both modes. The same binary implements both branches. The checker stores early physical Retry separately from the registered 120-tick cutoff. A comparison with an incomplete branch must retain that technical or early endpoint.

The guest branch releases one token and supplies the 30 words directly in C. The host branch receives the same cached camera first and sends the subsequent 29 masks through the existing SSH relay. The guest checks those words against the same compiled tape. Both branches buffer the same packet headers, 96×112 gray playfield and RGB HUD, two XImage hashes and native state brackets. For fresh operations, the C observer waits until 12 ms after the measured freeze onset if the request is ready earlier. Per-row readiness, requested deadline, actual apply and resume times are recorded. The first cached freeze spans save/load and is excluded from timing comparisons.

To score the published six physical restores, extract the release archive in a fresh directory. The scorer uses the included passive readers, NumPy and Pillow. Matplotlib is needed only for the figure.

```sh
python score.py RAW RAW/protocol.json passive-parent measured-results.json
python plot.py RAW tape-parity.png
```

To exercise the C transport with the previously captured Endeavor image tape, obtain `reference-words.bin` and the 31-camera `repeat1/original-gray-hud.bin` from the earlier release. The latter is contained in the repeat1 evidence archive. Python 3.12+ on Linux and a C11 compiler suffice. The fixture checks the real tape and image hashes, wrong clock and wrong mask, all 30 admitted requests, and the exact 31 photographed byte arrays. The fixture opens no display. [Endeavor fixed-input sources](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-kvm-fixed-input-renderer-21769801)

```sh
python validate_fixture.py passive-parent reference-words.bin repeat1/original-gray-hud.bin fixture.json
python build.py passive-parent reference-words.bin new-build
cc -std=gnu11 -O2 new-build/record_actor.c -o new-build/direction-probe -ldl -pthread -lm
```

`release_tape.py` implements the two release mechanisms; `guest_tape.h` runs inside the observer. A fresh isolated runtime must bind the compiled source and original case directories, restrict guest SSH to its private loopback port, and verify the original menu and resource bytes before the snapshot. A saved snapshot already containing a different observer cannot run this comparison. The observer's socket reads are restricted to the registered recorder interface. Actual host addresses, login material, game executable and game data are excluded. [Original measured results](../../../../results/2026-11-26-original-camera-training/th07-guest-fixed-tape-21769802/)
