# TH07 Normal Letty replay diagnosis

Both official replays were selected from the longest ordinary Stage 1 credits. The same first contact-PPO controller played both original games with default resources and zero continues. Each registered replay was measured once. The held original contributes outcome evidence only.

| Original | First original name glyph (lives/Bomb) | Nonspell 1 (lives/Bomb) | Lingering Cold (lives/Bomb) | Fatal contact | Spell HP at entry Å® contact (% removed) | Shoot held during spell |
|---|---:|---:|---:|---:|---:|---:|
| 21770821 (TRAIN) | 5980 (1/0) | 5947 (1/0) | 8112 (0/0) | 8683 | 1700 Å® 1509 (11.2%) | 94.0% |
| 21770831 (HELD) | 5948 (1/0) | 5919 (1/0) | 8320 (0/0) | 8838 | 1700 Å® 1570 (7.6%) | 94.6% |

Phase entries require adjacent native samples under the frozen phase signatures, verified original words and matching source stocks and score. The stage-specific encounter clock runs from the first confirmed phase sample to the final original contact. All HP values appear as twice-read original boss memory. The original code computes its HUD health fraction from fields +0x2bb8 and +0x2bbc. The fraction of spell HP removed uses the measured phase entry as its denominator.

Input consumption in replay mode matches the ordinary native record at tick minus one. Stock, cumulative Bomb use, score, and (where the source recorded it) player position and state are compared at the same tick. Each per-source report preserves every disagreement. Source 21770831 has no independent ordinary player position/state archive. Replay coordinates for that case are labeled accordingly. The three photographs for each case come from the ordinary controllerÅfs sampled images, with the actual photograph tick shown.

Boss world coordinates and the bullet-damage immunity flag were unavailable. A long duration holding shoot, limited HP loss, and player movement can be measured independently. These observations do not establish the cause of lost damage.

![Original camera and HP witnesses](letty-phase-witnesses.png)

The whole-lifetime gate failed for both sources, and the phase-event gate passed for both. For 21770821, four score reads and six pose/state reads disagreed at isolated ticks. All six pose/state disagreements coincide with actual Bomb activations in the signed source. For 21770831, eight score reads disagreed. Both replays reproduced every compared current/previous input pair and every claimed contact, miss, boss phase and terminal inventory. The two ordinary and replay displays did not have byte-identical pixels at any of the sampled matching ticks. Held 21770831 has no original pose log. [Full source, code and ordinary camera archive](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-ordinary-letty-phase-two-originals.zip)
