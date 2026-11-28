# Audit human Bomb use in the TH07 retail replay viewer

Use the original SHA-matched Stage 1 replay archive for a single author. Unpack the archive into an empty directory. With Python 3.11+ and NumPy installed, run

```sh
python audit_spend.py --case /path/to/unpacked/archive --protocol /path/to/protocol.json --output /path/to/new-verification
```

The verifier regenerates the signed numerical event receipt and per-camera native-spend labels from the original near-tick inventory log plus the independently decoded six-stage replay stream. Compare the output hashes to the published resource receipt and release manifest. The `positions.npz` file identifies original image rows and precalculated four-head imitation targets. Keep target `human_requested_X` separate from `actual_native_bomb_spend`. Include the latter in a loss only where `verified_actual_spend_label` is true.

The read-only Linux sensor was compiled for the existing isolated licensed TH07 1.00b game environment with `cc -O2 -I.. retail_bomb_sensor.c -ldl -lm -o sensor-v2`. It samples the retail replay manager, reads the stage-local tick on both sides of the stock observation, and captures the original X11 playfield every four ticks. Source activation verification also compares the consumed current and previous input words against the registered replay. Original game code and replay files remain with their respective owners.

[Study, original ZIPs and protocol](../../../../results/2026-11-26-original-camera-training/th07-human-bomb-source-expansion/README.md)
