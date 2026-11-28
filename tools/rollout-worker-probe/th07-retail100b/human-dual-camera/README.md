# Replay capture and independent verification

The two observations use one bracketed X11 image, the same original Stage 1 clock and the same current/previous key words. The high-resolution observation is 224×192 and the low-resolution observation is 112×96 in array order. The observer writes to a separate bounded compression thread. Both native stage transition and writer drain are required before a source can seal.

Compile in a Linux environment compatible with the Wine container ABI. The observer uses the parent directory's read-only game locator:

~~~sh
cc -std=gnu99 -O2 -I.. retail_dual_sensor.c -lpthread -ldl -lm -o sensor-v2
~~~

The private Wine/Xvfb replay menu startup matches the [Stage 1 original capture](../capture_registered_replay.py). Select the source file from its signed TRAIN roster. Start the compiled observer in the private original instance with TH07_STAGE=1 immediately before the final playback confirmation. Mount its writable capture directory as /capture. The monitor writes two gzip streams, sparse original crop witnesses, original clocks and input observations. The registered source metadata and original build hashes must accompany each raw case before verification.

The exact original replay can be obtained using its public source URL in the study protocol. From an extracted signed case and a local copy of the registered replay, reproduce the labels and signed source receipt in a distinct output directory:

~~~sh
python qualify_source.py --study path/to/study --case path/to/extracted-case --replay path/to/public-01.rpy --output path/to/recomputed/01-s1 1
~~~

For a training window with five source rows [j−4,j−3,j−2,j−1,j], use native clocks separated by exactly four ticks. The four two-channel states carry current grayscale and the absolute difference to its preceding grayscale. A K1 model uses the last state. Both resolutions, both history lengths and all four action labels use the same ending row j. Movement is row-major 9-way; focus and shot read the next consumed action word, and Bomb is a rising edge over the next four native ticks. The label archive also retains the original per-tick key words. Checksums in the study manifest identify each stream and the exact shared window set.
