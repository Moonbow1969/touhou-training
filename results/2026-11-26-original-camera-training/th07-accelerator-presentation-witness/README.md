# Where TH07’s restored camera diverged

**Two restores showed the same 119 consecutive playfield images through the last sampled action boundary. At 15 of the 30 native decision clocks, the camera saw adjacent images from that same sequence.** At the other 15 it saw the same image. Both restores consumed the prescribed 120/120 native key slots, and the independently measured player positions, hitbox, stocks, and miss counters agreed at 30/30 clocks.

The original Wine D3D8 game rendered through Mesa llvmpipe on a private Xvfb display. The display server observed full-frame MIT-SHM PutImage writes to the game’s render child, roughly 60 per second at rest. The server reported zero native Present-completion events in these recordings. We counted actual writes to the game drawable and attached SHA-256 digests from separate 384×448 reads of the visible playfield. The first write in each restore had the same absolute Wine client sequence, 10418, the same source memory segment, and the same pixels. Every subsequent write had exactly one independently captured playfield digest during the registered observation.

| Physical measurement | Restore 1 | Restore 2 |
|---|---:|---:|
| Complete four-tick input windows | 30/30 | 30/30 |
| Original camera digests found exactly once on the independent display timeline | 30/30 | 30/30 |
| Framebuffer writes / separately sampled playfields during the entire 6.5 s recorder window | 330/330 | 330/330 |
| Median extra time for a display probe’s XGetImage call | 1.22 ms | 0.98 ms |
| Guest elapsed time for 120 original ticks | 2.619 s | 2.596 s |

The ordinal of the sampled image was always `native_tick − 130` or `native_tick − 129`, using zero for the first shared write. Hashing the full output of the original camera separately from the playfield confirmed that the inventory HUD stayed equal at every decision. Comparing by the raw Wine X client request number alone would have missed five of the 15 disagreements because non-drawing requests also increment that number.

The original observer read 640×480 from the X root. The diagnostic’s X RECORD filter covered the original game window and its render descendants, so its trace omits those root read requests. We bound each original camera to the displayed timeline through a unique byte-exact digest of the independent playfield read. The maximum time difference between the midpoint of the independent read and the original camera clock was 7.92 ms. The result isolates frame selection for the observed fixed tape. Unmeasured internal simulation fields and future policy branches remain unqualified.

Both engineering restores used the original 21769802 guest-local word tape. They introduced no new Game Start, training row, held run or checkpoint. The protected snapshot was retained and the guest ended paused. The 698,671-byte raw archive has SHA-256 `77258da3ff24dd1c7bb02e3782353659e0308bc7b66f7cc625b5cd90668e7d92`. [Physical display and original input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-21769802-display-witness.tar.gz) · [All 30 observed bindings](independent.json) · [Earlier fixed-tape comparison](../th07-guest-fixed-tape-21769802/)

To independently rescore, extract the display evidence and the preceding 21769802 fixed-input source. Invoke `analyze.py DISPLAY_RAW PREVIOUS_RAW PASSIVE_READERS result.json` using the previous study’s published native readers and NumPy/Pillow. [Display recorder and scorer](../../../tools/rollout-worker-probe/th07-retail100b/presentation-witness/) · [Native journal readers](../../../tools/rollout-worker-probe/th07-retail100b/guest-fixed-tape/passive-parent/)
