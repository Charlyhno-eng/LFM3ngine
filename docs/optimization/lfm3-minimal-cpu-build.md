# LFM3-only CPU build and binary size

The llama.cpp b11960 archive went from 5.23 MiB to 1.23 MiB and from
1,769 files to 210. The build already ran inference on the CPU. The archive
now omits the other GGML backends, the upstream tool dependencies under
`vendor/`, the unused model download script, and every model implementation
except `lfm3.cpp` and its shared `lfm-base.cpp`.
The retained upstream C and C++ files are unchanged. The archive's root
`CMakeLists.txt` skips `vendor/`, and `ggml/src/CMakeLists.txt` registers
only the CPU backend.
The deterministic archive uses sorted paths, zero timestamps and numeric
owner and group zero. Upstream license files are retained.

The model factory now dispatches only to LFM3. The engine precomputes the
assistant turn header with its empty reasoning block when it opens the
model. This removes the alternate LFM2 prompt and prefill paths.

Release builds use function and data sections so the linker can discard
unreferenced code. The inference module went from 4.34 MiB before the
cleanup to 4.31 MiB with the LFM3-only archive and 3.58 MiB with linker
section collection. The shipped engine entry point stays available for
on-demand loading.

## Benchmark

Runs used native GCC 13.3 Release builds on a Core i7-1195G7, with
LFM3 1.7B Q4_K_M, a warm GGUF, four inference threads, seed 2026, default
sampling, and 96 generated tokens per turn. The 4,096-token cases used
one prompt each. The 8,192-token case asked for a Python LRU cache and
then an example using the same conversation context. Each case ran
three times per build, rotating the build order in each round.

| Prompt | Before, tok/s | LFM3-only CPU archive, tok/s | With linker section collection, tok/s |
| --- | ---: | ---: | ---: |
| Linux page cache | 27.39 | 26.69 | 27.08 |
| Cartographer story | 27.29 | 27.05 | 27.24 |
| LRU cache, first turn | 27.39 | 27.37 | 27.57 |
| LRU cache, follow-up | 27.17 | 26.92 | 27.13 |

All replies matched byte for byte. The table reports median decode rates.
For the retained configuration, the median time to first token changed
by at most 0.02 seconds, and the median peak RSS by less than 1 MiB,
relative to the baseline. The archive and linker changes were kept.

Both terminal modes built and ran in an isolated network namespace on
Linux x86-64. The interactive check verified that the engine module was
absent at the welcome screen and that a running response could be stopped.
The line-oriented check recorded no network system calls during a reply.
