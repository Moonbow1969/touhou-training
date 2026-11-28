# Lossless transport for native branch archives

Two signed twenty-one-branch ordinary originals contain repeated common native prefixes. A streaming level-3 Zstandard pass with long-distance matching and a 128 MiB maximum window reduced their combined transfer payload from 107.02 MB to 65.74 MB, a 38.6% reduction. The test decoded each alternative to exactly the same raw TAR length and SHA-256. Current gzip custody artifacts and gameplay timing remain directly verifiable.

| Exact original | Gzip bytes | Wide-window Zstd bytes | Payload change |
|---|---:|---:|---:|
| 21772121 | 47,073,681 | 30,870,098 | −34.42% |
| 21772137 | 59,947,795 | 34,865,442 | −41.84% |

On the measurement machine the level-3 long-window transcode, including reading and decoding the original gzip file, took 0.94 and 1.27 seconds. Decoding and independently hashing the exact TAR took 0.16 and 0.20 seconds. These costs describe post-episode transport. Existing runners still archive the original signed gzip format for custody. [Exact payload hashes and other settings](branch-archive-transport-bench.json)
