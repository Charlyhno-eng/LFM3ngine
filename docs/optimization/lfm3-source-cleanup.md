# LFM3 source cleanup

The bundled llama.cpp b11960 archive went from 36.89 MiB to 5.23 MiB.
The smaller archive retains the build inputs and upstream licenses.
Its retained files match the original archive byte for byte. Upstream
model assets, examples, test suites, conversion tools and documentation
were dropped. The benchmark's experimental layer-skipping draft path
was removed after it [reduced decode throughput](lfm3-cpu-speculation.md).

## Validation

Both benchmarks used native GCC 13.3 Release builds and LFM3 1.7B Q4_K_M
on a Core i7-1195G7. Runs used a warm model file, four inference threads,
a 4,096-token context, seed 2026 and the default sampler. Each executable
generated 96 tokens per run. Each prompt ran twice per executable, with
the order reversed in the second round.

| Prompt | Before, tok/s | After, tok/s |
| --- | ---: | ---: |
| Linux page cache under memory pressure | 26.60 | 26.33 |
| Cartographer story | 26.68 | 26.76 |
| Python LRU cache implementation | 26.68 | 26.55 |

The rates are medians. All paired replies matched byte for byte. The
compiled `.text` sections matched for both the regular benchmark and the
chat's inference module. The cleanup was kept.
