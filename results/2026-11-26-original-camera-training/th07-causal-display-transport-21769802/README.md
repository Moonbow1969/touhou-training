# Fixed original display frame over two action transports

Three of four preregistered releases from one TH07 source reached the 120-tick boundary. Both host-relayed releases and the first guest-local release consumed 120/120 original input slots each. Their preselected display images were byte-identical at all 30 checks from native tick 132 through 248. The original unfenced capture matched on eight of those 30. Across all four releases, all 19 shared fenced images matched, compared with five ordinary images.

| Release order | Path | Verified native inputs | Last signed camera | Median packet to forwarding | Max packet to forwarding | Median freeze to applying the input |
|---|---|---:|---:|---:|---:|---:|
| 1 | Guest | 120/120 | 248 | 0.157 ms | 1.260 ms | 12.212 ms |
| 2 | Host relay | 120/120 | 248 | 0.819 ms | 1.358 ms | 12.170 ms |
| 3 | Host relay | 120/120 | 248 | 0.711 ms | 1.318 ms | 12.162 ms |
| 4 | Guest | 80/80 through the observed prefix | 204 | 0.149 ms | 0.244 ms | 12.188 ms |

The relay included the complete causal camera, four-byte reply and SSH over host loopback. Median round trips for the two restores were 0.650 and 0.535 ms. Their maxima were 1.084 and 1.062 ms. The three complete 120-tick intervals took 2.298, 2.387 and 2.305 seconds. The fourth native observer logged ticks 207 and 209 with no direct tick-208 camera. The recording's previous-word slot still verified input at 208. The fixed-tape worker returned status 71 before another action; the original reason the observation missed that boundary remains unresolved.

No physical run was replaced. The comparison measures restored engineering suffixes of one source, with zero optimizer or held benchmark rows. The full-cohort repeatability criterion remains open.

The raw package is 2,159,392 bytes with SHA-256 `4f3abe0dd66beba6a0925d589959a42f294f51fe6a4b2521b6a760dc7b18b986`. [Download the four original sources](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-21769802-causal-transport.tar.gz)

Recompute using `transport/score_transport.py RAW PRIOR_TAPE PASSIVE_PARENT independent.json` from the presentation-witness tool directory. The corresponding fixed word tape and public verifier are linked from the parent directory.
