# Does the frozen parent raise Bomb probability when human players actually spend one?

The six verified Bomb uses ranked above 30 of 48 matched control frames (62.5%). Four of the six ranked above their local control median. The parent assigned only 1.09% to 1.67% Bomb probability at the six actual uses. XephyrEnigma’s three uses and TORI’s single use ranked above their local medians. Both Henry.T uses ranked below. Averaging within each of these three players first gives 61.1%.

| Human player | Native X tick | Stock change | Parent p(Bomb) | Control median | Rank of 9¹ | Human direction / parent mode |
|---|---:|---|---:|---:|---:|---|
| XephyrEnigma | 3079 | 3 → 2 | 1.420% | 1.324% | 3 | down-left / neutral |
| XephyrEnigma | 8171 | 3 → 2 | 1.658% | 1.275% | 2 | neutral / neutral |
| XephyrEnigma | 8671 | 2 → 1 | 1.673% | 1.288% | 2 | down / neutral |
| TORI | 2186 | 3 → 2 | 1.283% | 1.245% | 3 | up / up |
| Henry.T | 2252 | 3 → 2 | 1.086% | 1.389% | 8 | up-right / up |
| Henry.T | 4607 | 2 → 1 | 1.169% | 1.336% | 6 | up / up |

### Requested X without a Bomb spend

| Human player | Native X tick | Stock change | Parent p(Bomb) | Control median | Rank of 9¹ | Human direction / parent mode |
|---|---:|---|---:|---:|---:|---|
| RainingDonuts | 9371 | 3 → 3 | 1.239% | 1.608% | 8 | neutral / neutral |
| XephyrEnigma | 7416 | 2 → 2 | 1.344% | 1.098% | 1 | down / neutral |

¹ Rank 1 is the highest Bomb probability among one event and its eight controls. Each control belonged to the same replay and had the same positive Bomb inventory and spare lives. Control targets were fixed 32, 64, …, 256 original ticks before the event camera, with an eight-tick tolerance. The raw record confirms there was no X request or spend in its action window and no X onset or missed life in the preceding 180 ticks. Every registered target yielded a valid control.

The model saw only each original 96×112 gray image and its absolute difference from the exact same-stage camera four ticks earlier. Replaying the production camera service reproduced every probability for all 72 observed frames exactly. The [full scores](ranking.json) include focus, shoot, movement, decoded current/future inputs, stock, image hashes and every matched control. The [protocol](protocol.json) fixed selection before model inference.

This TRAIN-only retrospective uses three positive authors and six real spends. These local rankings measure concordance with their timing; they cannot establish a gameplay improvement, a general sensitivity, or an optimal Bomb decision. The human replay buttons and later inventory are evaluation labels. No model was fitted or evaluated on held authors.

### Reproduce

Place the four [public replay-capture archives](../th07-human-bomb-source-expansion/README.md) in the source study’s corresponding stages/<id>-s1 directories alongside its checked-in enrollments and manifests. Supply the frozen chained-six-game-ppo TorchScript checkpoint with SHA-256 a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e. Run from the repository root with Python, NumPy, and CPU PyTorch. Adding --require-raw-replays requires the hash-verified original replay th7_01.rpy in each source directory; this diagnostic verified all four original files.

```sh
python scripts/score_th07_human_bomb_parent.py --protocol /path/to/diagnostic/protocol.json --source /path/to/th07-human-bomb-source-expansion --policy /path/to/chained-six-game-ppo/policy.ts --output /tmp/ranking.json
```
