# Original TH07 same-state action experiments

An isolated KVM guest runs TH07 retail 1.00b through Wine. These engineering runs started on Normal at Letty’s Lingering Cold in thprac, with Reimu A, two spare lives, three Bombs and full power. The observer used the original game camera and recorded consumed inputs, game clock and inventory for verification. Identifying a repeatable practice selection took a separate cold-reset diagnostic.

| Physical test | Measurements |
| --- | --- |
| Independent cold starts, identical requested prefixes | First different camera at native tick 36 for each of two practice entries, before their first actual input difference. Each pair matched 8 of 599 sampled camera, clock and stock tuples. |
| Restore the same saved state twice at tick 516, send the same controls | 121/121 decoded camera arrays and original state tuples match. Each branch delivered 120/120 exact four-tick action windows over 480 actual ticks. |
| Hold versus Bomb at tick 260 with two Bombs | Original game consumed the assigned Bomb key for four ticks. Neither branch spent a Bomb in the intervention window. Cameras and stocks stayed identical over 480 ticks. |
| Hold versus Bomb at tick 372 with two Bombs | One assigned action moved the first actual spend from tick 462 to tick 374. Both branches spent two Bombs and lost zero lives over 480 ticks. Both ended with two spare lives and zero Bombs. |

The original VM spends 3.04, 43.21 and 82.09 seconds saving the three successive anchors and 5.93, 6.32 and 8.02 seconds restoring them. The disk overlay grew to 7.38 GB. These are individual observations. Use a bounded snapshot rotation before estimating training throughput, and keep the raw proof available before retiring a snapshot. Lowering all cold menu key dwells failed all three attempts to reach the selected section. The original timing reached the correct section on all three matched attempts and took 34–35 seconds to release the policy.

The separate [stocked-miss visual probe](stocked-miss-probe/report.json) uses 10,620 camera observations from 16 TRAIN credits. There were 136 cases followed by an observed miss within 32 native ticks. Out-of-fold evaluation by source credit gave AUROC 0.682 and average precision 0.079. The native phase, clock and inventory reference gave 0.620 and 0.026, respectively. The exported two-image risk model was fitted across all 16 TRAIN credits after that evaluation and ranks candidate anchors for data collection. Its output estimates observed risk under the source behavior. An actual same-state intervention is needed to estimate how a Bomb changes that risk.

These are eligibility and reproducibility checks. They establish native treatment realization in one of the two attempts. They provide no demonstrated life saving and do not estimate original Normal clear rate.

[Compressed original frames, consumed inputs and QMP receipts](https://github.com/Moonbow1969/touhou-training/releases/download/camera-training-2026-11-26/th07-original-kvm-branch-native-evidence.zip) · [Per-file SHA-256 inventory](native-evidence-manifest.json) · [Collection and scoring source](source/)
