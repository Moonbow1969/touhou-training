# Endeavor native route measurements

Four new TH07 1.00b Normal Reimu A games started with two spare lives and three Bombs. Two reached the registered tick 2200. They produced 42 recorded suffixes. All four openings remain outside the scientific training set.

| Original | Registered tick | Physical result |
|---|---:|---|
| 21772122 | 3200 | The observer advanced from 316 to 324, skipping decision tick 320. |
| 21772124 | 2200 | 21 recorded branches. One suffix lost a four-tick decision. Three more had incomplete native state observations. |
| 21772126 | 3200 | The observer passed decision tick 1572. |
| 21772128 | 2200 | 21 recorded branches. At prefix tick 560 the original consumed the preceding key for one more tick. One continuation also missed a decision. |

The two fixed control duplicates agreed with the free branch on the full recorded key and event tapes. The first contact occurred respectively 131 and 49 native ticks after the anchor. The all-field native comparison agreed at all 131 commonly observed ticks out of 133 in the first source, and all 53 ticks in the second.

The 42 physical game restores took a median of 10.957 seconds. The interdecile range was 8.139 to 12.751 seconds. The two original saves took 60.430 and 17.008 seconds.

In the separate 1664 MiB game-free guest, saving a matched 960 MiB RAM workload took 13.452 seconds on ext4 and 2.095 seconds on tmpfs. Median restore time over four measured repetitions following two warmups was 14.911 and 1.024 seconds. Every restored RAM witness matched its initial bytes. Storage order was ext4 then tmpfs. The comparison covers this guest workload.

The [download manifest](release.json) records exact sizes, SHA-256 digests and the independent download check for every raw data or source archive. The [native dispositions](native-source-summary.json) and [timing measurements](qmp-restore-attribution.json) preserve all cold original starts.
