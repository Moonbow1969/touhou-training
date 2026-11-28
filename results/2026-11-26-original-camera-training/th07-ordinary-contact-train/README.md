# Direct contact readback during an ordinary TH07 Normal credit

Two independently initialized original TRAIN credits use the frozen parent and its standard camera input. A separate process observes the original player's state, countdown, stocks, consumed word and replay event while the parent plays. It takes no gameplay actions. Original Game Start uses Normal Reimu A with two spare lives and three Bombs.

The registered contact label requires a directly observed transition from controllable state 0 into state 2 and a matching native collision event. The original replay and spent Bomb counters distinguish committed misses from confirmed deathbombs. Camera-to-contact labels require a complete native witness interval. Unknown native intervals stay explicit. [Registration](protocol.json)

Both real credits verified. Accelerator yielded 3,915 direct native ticks and Endeavor 8,478, with no conflicting retained tick. Six directly observed collision onsets led to committed misses 15 ticks later. The separate stocked practice witness has a directly observed deathbomb and a 13-tick committed miss. [Stocked practice witness](https://github.com/Moonbow1969/touhou-training/releases/tag/th07-nonspell1-phase-witness-21770501)

Across the two Game Starts, there are 1,695 controllable camera contexts, including 1,678 with complete 64-tick contact labels and 69 positives at that horizon. Median sampling cost was 12.2 µs on Accelerator and 18.2 µs on Endeavor. The two physical games are the independent units.
