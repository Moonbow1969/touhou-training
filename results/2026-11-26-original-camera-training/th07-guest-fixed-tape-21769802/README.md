# TH07 fixed-input snapshot replay on Accelerator

**Moving the input tape into the guest did not make restored playfield images repeatable.** Three guest-local restores agreed on 15 of 30 fresh images. Three SSH-stepped restores agreed on 20 of 30. The original consumed all 720 prescribed native key slots. At the same ticks, every pair of restores agreed on the measured player coordinates, hitbox, spare lives, Bombs, power, misses, and input words.

| Measured over three restores per mode | Guest-local C tape | Host-stepped SSH tape |
|---|---:|---:|
| Host releases or key commands per restore | 1 | 30 |
| Fresh playfields identical across all three restores | 15/30 | 20/30 |
| Identical playfields within individual pairs | 19–21/30 | 22–24/30 |
| Native key slots verified against both live reads and the original recording | 360/360 | 360/360 |
| Full four-tick windows with all four correct words | 90/90 | 90/90 |
| Median original time for 120 ticks | 2.406 s | 2.252 s |
| Median host time from release invocation through observed seal | 2.743 s | 2.651 s |
| Median original freeze onset to completed key application | 12.223 ms | 12.226 ms |
| Fresh requests ready after the 12 ms target | 0/87 | 0/87 |

![Fraction of raw playfield pixels different at the same native clock across six restores](tape-parity.png)

One fresh TH07 retail 1.00b Normal Reimu A practice start reached the registered original camera at tick 128 in Letty’s “Lingering Cold,” with zero spare lives, zero Bombs, Power 128 and zero continues. On each restore, the controller played the same 30 immutable native words through tick 248. All six ended at the registered playable cutoff with zero misses and unchanged spare lives and Bombs. The cached snapshot camera was excluded from image comparisons. This engineering sample supplied zero training examples and zero held games. [Registered order and source hashes](protocol.json) · [Original menu with stock](zero-stock-original.png) · [Native source archive](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-21769802-guest-vs-relay.tar.gz)

The six restores shared one identical playfield at 8 of 30 clocks. At each of the other 22 clocks there were exactly two observed images, including at the final tick 248. The RGB HUD was identical throughout. Two reads of the full screen while the game was paused agreed at all 180 fresh boundaries. Every fresh input request in both modes was ready by the prespecified deadline. New camera/host traffic was absent between the guest-local release and the final seal. The guest-local route still produced repeated pixel disagreement. The measured runs give no throughput advantage to this short in-guest replay. Restoring the snapshot itself took 10.82–12.49 seconds. [Per-restore and all 15 pairwise results](measured-results.json)

The game’s live RNG, projectile positions, and delivered presentation IDs were unobserved. A further engineering comparison would need to bracket actual frame submission and completion. One option is to record the original D3D8 Present call’s sequence and the corresponding confirmed backend presentation at a native clock, then capture without selecting a frame based on the reference pixels. D3D call return can precede presentation, and XSync on the observer connection cannot certify completion of the Wine renderer’s work. No additional game is part of this result.

The compressed evidence archive is 2,106,310 bytes, SHA-256 `13d50b49abcba293b5fa7d7a806a85ffc0f85aac75645fc52f9b6767002adf37`. It contains native current/previous slots, the original recorded buffer, CRC-sealed journals, dual camera hashes, exact policy-visible gray/HUD pixels, per-window deadlines, stock and motion, six arm clocks, and the pre-registered protocol. The original case 21769701 and its paused VM were preserved. The new sibling VM also ended paused. [Download archived originals](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-21769802-guest-vs-relay.tar.gz) · [Collector and reproducible scoring commands](../../../tools/rollout-worker-probe/th07-retail100b/guest-fixed-tape/)
