# A live camera handoff from the registered TH07 display update

**One of two technical restores completed all 30 handoffs. The other stopped at tick 172 with an uncertain native input read.** Across the ten decision clocks both restored runs reached, the preselected playfield and RGB HUD were identical 10/10. The original unfenced cameras were identical 4/10.

| On the same original snapshot | Restore 1 | Restore 2 |
|---|---:|---:|
| First and last accepted native decision clocks | 132–248 | 132–168 |
| Accepted policy-visible camera handoffs | 30 | 10 |
| Source observation age of 0 / 1 / 2 native ticks | 15 / 15 / 0 | 3 / 5 / 2 |
| Median guest packet receipt to forwarding of the physical input | 0.163 ms | Partial source |
| Maximum guest packet receipt to forwarding | 0.277 ms | 0.254 ms |
| Inputs delayed waiting for a later confirmation | 0 | 0 |
| Independently sealed actual key slots | 120/120 | Open journal |

On encountering the genuine native tick-128 anchor, the controller kept the original frozen while a separate reader submitted a 2×1 marker read to the game window. The X server observed the marker, and a second native read confirmed tick 128 and the recorded previous word. After the acknowledgement the relay released the first original action. The first physical Wine framebuffer write after that marker became display ordinal zero. At decision tick `t`, the observer had already selected ordinal `t−130`. It read the playfield and HUD together, waited for server-order proof that the read belonged to that ordinal, and handed off the exact bytes before release of the next fixed input. This procedure used no reference-image lookup.

Restore 1 ran 120 original ticks in 2.372 s. For its 29 fresh action commands, freeze-to-applied time was 12.215 ms median and 12.325 ms maximum. The 30th fresh handoff was the playable cutoff with no next action. The earlier uninstrumented same-transport conditions took a median 2.252 s for host-stepped and 2.406 s for guest-local input over three runs each.

In restore 2, the reader initially confirmed native tick 170, Stage 1 and current/previous keys 69/69 around the selected image for tick 172. The immediate following native read could not confirm the clock, input cursor and both committed key slots together. The relay stopped before applying an action at 172. The original frozen base was preserved. This incomplete source limits the 30-decision reproducibility claim. [Registered definition](registration.json) · [Independent results](independent.json) · [All original source evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-21769802-armed-handoff.tar.gz) · [Display reader and shadow interface](../../../tools/rollout-worker-probe/th07-retail100b/presentation-witness/)
