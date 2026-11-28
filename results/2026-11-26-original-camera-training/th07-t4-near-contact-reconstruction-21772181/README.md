# Reconstructing the first eligible original contact in A181

The first qualified contact was native tick 2529. We selected tick 2496 before restoring the opening checkpoint, then replayed only the original applied M4 inputs through tick 2560. All 2,493 native rows from ticks 4–2496 matched the live source, as did all 65 rows from 2496–2560. The original raw contact events appeared on ticks 2529, 2531, 2533 and 2535 in both trajectories. The original miss committed at tick 2544 in both.

Of 640 original camera packets, 631 were bit-identical in RGB. Across 640 inferred decisions, 16 two-channel policy inputs differed, one changed the movement argmax and three changed the movement sampled under the same random draw. These inferred alternative actions were recorded only for diagnosis. The original game physically received the factual action tape throughout.

| Relative to pivot | Native tick | Identical current RGB | Identical complete actor input | Movement total variation | Top movement | Common-RNG sample |
| --- | ---: | --- | --- | ---: | --- | --- |
| −24 | 2472 | Yes | Yes | 0 | 5 on both | Same |
| −12 | 2484 | Yes | Yes | 0 | 5 on both | Same |
| −4 | 2492 | No | No | 0.0635 | 5 on both | Same |
| Pivot | 2496 | Yes | No | 0.1816 | 8 on both | Same |

The actor consumes current grayscale and the absolute difference from the previous decision. Although the current RGB matched at the pivot, the difference channel inherited the mismatched tick-2492 frame. Machine-readable evidence includes the actual camera hashes, actor inputs, all four heads on both images and the exact sampled actions. This is one engineering reconstruction. Its outcome contributed zero optimizer rows.
