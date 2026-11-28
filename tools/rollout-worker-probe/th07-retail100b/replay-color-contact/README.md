# Original replay display reader

Build the per-case reader with X11 and zlib development libraries using the specified case's frozen targets.h. The host implementation used a glibc 2.36 compatible ELF, validated inside the runtime before the replay entered Stage 1.

```sh
cc -std=c11 -O2 color-reader.c -lX11 -lz -lm -o color-reader
```

The first source uses the targets and 96 MiB RGB limit in this directory. The physical controller expects a private directory with registration.json, input/th07.exe, input/th07.dat, raw/th7_01.rpy and tools/{start.sh,title-ref.png,color-reader}. Provide the licensed original files and the exact CPU Wine/Xvfb image bound by the registration. The observer accepts only the matching process and 640 × 480 original client. Use an empty case directory for each attempt. The menu routine selects Replay and the recorded Stage 1. After the final menu confirmation the game consumes its own playback input.

The paired native fields, RGB layout and reproduction commands are in the companion results. All storage offsets refer to independent compressed streams, each expanding to 448 rows of 384 RGB pixels.

For sources 21770622 and 21770626, the followup directory contains the exact capture scope, reader, and per-source target table. To reproduce a build, copy the shared passive_onset.c and snapshot_exact.h plus the followup reader into a fresh build directory, name the appropriate target table targets.h, and run the same compilation command there. These longer replays use the preregistered 128 MiB RGB cap and a longer native wall-time allowance.
