# When the native miss counter is too late for a movement intervention

Seed 21769601 completed the first automatic run of the prospective original TRAIN queue. The original miss counter changed at t1052 and the signed 16-tick lookback selected t1036. All nine direction masks were consumed by the original for exactly eight ticks. The nine branches gave a +16-tick miss, and the neutral duplicate and natural reference matched.

All eight shared original camera packets from t1036 through t1064 were byte-identical across all directions, including the RGB HUD crop. In the two previously accepted 32- and 48-tick lookback sources, seven of the eight nonneutral directions produced camera differences at the first four-tick observation. The short-lookback state is useful for checking overall risk calibration and does not distinguish directions. These outcomes come from three different original random seeds. The recorded miss counter does not locate the earlier collision or establish when movement ceased to affect the internal player state.

The twelve original tapes account for 11,280 native ticks and 198.26 seconds of original capture, or 56.90 native ticks per second. Repeated advancement before the intervention accounts for 10,896 ticks, 96.6% of the logged originals. The logged save and restores add 88.42 seconds. These intervals establish a lower bound of 286.67 seconds for acquisition before additional setup and transfer. The repeated prefix consumes rollout time and contributes no extra independent training state.

The next source uses its originally registered 32-tick lookback. A separate native engineering recorder is measuring same-tick camera and player state so future source selection can distinguish a collision from the later miss counter.

[Original input windows, cameras and terminal evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-direction-train-21769601.zip). SHA-256 `649cd99e46cdb4fafc9f74b98f1feee7b9dc5be2decf4b8ed50f1acc7e0323c4`.
