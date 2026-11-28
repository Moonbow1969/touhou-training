# Original TH07 paired cameras during eight human replays

Eight distinct signed TRAIN authors played back in the original TH07 retail engine, Normal Reimu A Stage 1. The seven new authors used the same fixed 30-window test as Green Spell. The original replay, its native current/previous control slots and the same-pass legacy camera established 238 usable paired targets out of 240. Each fenced frame in those 238 was published before the legacy camera capture ended. There were 228 targets with an eligible immediate predecessor on both camera paths.

None of the 238 paired grayscale images was byte-identical. The fenced image came from one native tick earlier in 45 windows and two earlier in 193. This timing difference is measured during native human playback. It does not establish which observation improves original-game survival.

| TRAIN author | Host | Usable / scheduled | Targets with both histories | Median absolute gray change (0–255) | Original evidence |
|---|---|---:|---:|---:|---|
| Green Spell | Accelerator | 30 / 30 | 29 | 1.738 | [Raw camera and input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-greeny-replay-paired-camera.tar.gz) |
| lipers | Accelerator | 30 / 30 | 29 | 1.604 | [Raw camera and input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-shadow-author-02.tar.gz) |
| SEO | Accelerator | 30 / 30 | 29 | 1.755 | [Raw camera and input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-shadow-author-09.tar.gz) |
| SpanishInquiry | Accelerator | 30 / 30 | 29 | 1.404 | [Raw camera and input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-shadow-author-12.tar.gz) |
| GuppyForce | Accelerator | 29 / 30 | 27 | 1.393 | [Raw camera and input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-shadow-author-14.tar.gz) |
| STL | Endeavor | 30 / 30 | 29 | 1.538 | [Raw camera and input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-shadow-author-03.tar.gz) |
| Talaysen | Endeavor | 30 / 30 | 29 | 1.643 | [Raw camera and input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-shadow-author-11.tar.gz) |
| Sitha | Endeavor | 29 / 30 | 27 | 2.083 | [Raw camera and input evidence](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/original-th07-replay-shadow-author-13.tar.gz) |

GuppyForce at tick 144 and Sitha at tick 200 lacked a successfully bracketed same-tick legacy camera. Both original sources continued through the registered endpoint. These two targets and the affected history pairs remain missing. Every author is represented once, with no repeat chosen by camera or game outcome. The individual qualification receipts retain each original word, exact clocks and both camera hashes.

The eight raw packages total 28,911,785 bytes, each verified against the release digest. The Green Spell source and its pre-playback setup failure remain under the preceding pilot study. Author replays can be obtained from the original URLs in the per-source registrations. The packages contain capture evidence and exclude the game executable and game data.

The seven new sessions ran sequentially within each of two isolated CPU lanes, using cores 10, 12 and 14 on Accelerator and Endeavor. Their own replay streams supplied the gameplay inputs. The separately scheduled ordinary policy sessions used other CPU allocations. This dataset supplies an early-window engineering comparison; a stage-wide outcome requires its own measured population.
