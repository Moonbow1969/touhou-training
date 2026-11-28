# TH07 original opening replay-equivalence pilot

The test asks whether the exact keys sampled during live play can reconstruct one original TH07 trajectory after restoring its starting VM state. The original is retail TH07 1.00b, Normal Reimu A, from ordinary Game Start with all four action heads sampled by the frozen parent.

Three distinct checkpoints preserve the original at tick 4, the live trajectory at tick 2200, and the trajectory reconstructed from the applied original input words at tick 2200. Admission requires matching player state, position, stage clock, inputs and original events at every native tick of the overlap. Each side must also match every original input slot to the command it received. Legacy-gray/HUD and RGB frame comparisons are reported separately.

If the two original trajectories reach an admissible matching tick 2200, both checkpoint copies receive the same three predetermined 160-tick tapes and two matched learned-policy continuations. The learned continuations change only the initial 16-tick movement and suppress new Bomb on both sides. Terminal events and original stock remain observable.

The normal resource guard allows one KVM on two dedicated CPU threads with 1,664 MiB guest RAM and a 7 GiB disk-file cap. Before a new opening, the worker requires 11 GiB host memory available, 96 GiB free on the relevant persistent filesystem, an unused loopback endpoint and closure of both earlier Accelerator cohorts. A failed or uncontrollable original contributes its partial witness exactly once.

An offline regression read two previously archived original routes. From ticks 4 through 2200, all 2,197 native rows and original event/key slots matched. From ticks 2200 through 2360, all 161 matched. Altering one recorded input bit at tick 2210 was rejected at that tick.
