# Follow-up CPU decode experiments on 26 November 2026

The reference is the working tree after the [first November 26 session](decode-2026-11-26.md),
including the striped full-vocabulary verification path. The native Release IK
build used GCC 13.3, GNU OpenMP, four workers pinned to separate physical cores
and a 4,096-token context on the i7-1195G7. These tests used the local GGUFs.
The same process-wide peak RSS and first-token timing protocol applied.

The reference produced 60.56 tok/s (60.53–60.57) over three 384-token greedy
Mars runs on Bonsai 2 2B. Median first-token time was 0.35 s and median peak
RSS was 792.66 MiB. The trials below use references measured in the same sweep.
Each two-run sweep reversed variant order on the second run.

## Where decode time goes

An instrumented run measured graph operations and their following barrier on
worker zero using the CPU timestamp counter. It covered 39 single-token graphs
after the first eight. Compact PQ2 projections took 56.5% of the measured time,
including waits. The output head accounted for 13.2 percentage points of that
time. R8 projections took another 31.2%, including 17.6 points for FFN down.
The recurrent update accounted for 3.8%. Timings from the instrumented build
were used to locate hotspots. Throughput comparisons use regular builds.

A second instrumentation run counted zero activations after Q8_K128
quantization in the FFN down projections. Of 14,014,464 values, 0.82% were
zero. None of the aligned groups of four was all zero. Skipping zero groups
in this kernel would have saved no dot products on this run.

## Screening on Bonsai 2 2B

The shared Hadamard trial gave gate and up projections the same graph node
when their weights required the same sign vector and rotation. Two variants
also shared activation quantization and lookup tables. One computed each
projection in turn and the other alternated tiles between projections.

The four-trit lookup trial encoded each group directly in a byte and removed
sign handling in the lookup. It increased the packed weight size from 28 to
34 bytes per 128 weights. The R16 layout instead preserved the 34-byte size of
R8 and interleaved 16 output rows so a SIMD load could read both halves.

| Trial | Tokens | Reference tok/s | Trial tok/s |
| --- | ---: | ---: | ---: |
| R8 prefetch four groups ahead | 192 | 61.50 | 61.20 |
| Four independent R8 integer accumulators | 192 | 61.50 | 61.65 |
| Share only the Hadamard rotation | 192 | 61.60 | 61.49 |
| Share the rotation and lookups, then finish one projection at a time | 192 | 61.60 | 60.17 |
| Share the rotation and lookups, then alternate tiles | 192 | 61.60 | 60.28 |
| Four-trit lookup in the compact projections | 192 | 61.60 | 55.47 |
| Four-trit lookup also used for FFN down | 192 | 61.60 | 52.60 |
| R16 for FFN down | 192 | 60.74 | 61.34 |
| R16 for FFN down and attention projections | 192 | 60.74 | 61.55 |
| R8 extraction via GFNI | 128 | 61.45 | 61.48 |
| R16 extraction via GFNI for FFN down | 128 | 61.45 | 61.22 |
| R16 with next-block prefetch for FFN down | 128 | 61.45 | 61.92 |
| Unroll the R16 inner loop for FFN down | 128 | 61.45 | 61.25 |
| Use the eight-row AVX-256 VNNI path for single-token R8 | 128 | 61.12 | 59.43 |
| Use the two AVX-512 halves for consecutive activation groups in R8 | 128 | 61.12 | 61.41 |
| Specialize the compact decode kernel for 16 blocks | 128 | 61.12 | 61.11 |
| Claim two adjacent compact tiles | 128 | 61.12 | 59.99 |
| Claim four adjacent compact tiles | 128 | 61.12 | 59.94 |
| Replace compact tile claims with fixed worker ranges | 128 | 61.12 | 58.62 |
| Compile the compact kernel with Clang 18 | 192 | 61.31 | 59.92 |
| Compile the compact kernel with GCC `-O2` | 192 | 61.31 | 59.66 |
| Tune the compact kernel for Skylake AVX-512 | 192 | 61.31 | 60.40 |

Each trial in the table generated the reference text and token counts. The
four-trit lookup added between 22 and 25 MiB of peak RSS. R16 peak RSS stayed
within 1 MiB of the corresponding reference. Median first-token time went
from 0.33 to 0.35 s with R16 on FFN down and to 0.38 s with R16 in attention
projections as well.

The two-halves R8 kernel reads a full vector from the original eight-row
layout. It pairs the low and high halves with different parts of the input,
then combines the integer sums before scaling. It uses the existing layout
and batch kernels.

## Confirmation on Bonsai 2 2B

The two-halves R8 kernel and the R16 build covering FFN down and attention
were compared against the reference on the same four [workloads](decode-2026-11-25.md).
Each row gives median and range in tokens per second. The three builds
produced the same response and token count on each workload.

| Workload | Generated tokens | Sets of three runs | Reference | R8 with two halves | R16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mars story, greedy | 384 | 5 | 61.95 (60.84–62.16) | 61.09 (60.14–61.33) | 61.06 (60.00–62.33) |
| Linux page cache in French, seed 2026 | 192 | 5 | 61.44 (60.70–61.71) | 61.04 (60.76–61.19) | 61.44 (60.99–61.63) |
| Repeat a sentence, greedy | 139 | 3 | 136.01 (134.23–136.32) | 130.19 (129.92–136.30) | 131.74 (129.52–132.76) |
| Copy lines with different cities, greedy | 224 | 3 | 102.80 (101.43–103.08) | 103.56 (103.38–104.27) | 100.70 (99.43–100.96) |

Median first-token latency was 0.33 s with the reference and the R8
variant, and 0.36 s with R16 on both open-ended workloads. Differences
in median peak RSS were below 1 MiB across the four workloads. The R8
variant improved all three copy runs, with a median within-set gain of
1.43%, and had lower medians on the two open-ended workloads and repetition.
R16 slowed the copy and repeat workloads and took 0.10 s longer to produce
the first copy token in the median run.

## Other local GGUFs

The following runs used the greedy Mars prompt with four workers. Qwen 0.8B
and the PTQ1_0 model serve as checks on formats that bypass these PQ2 kernels.
All builds generated the reference text and token counts.

| GGUF | Tokens | Sets of three runs | Reference tok/s | R8 with two halves | R16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bonsai 2 4B PQ2_0 | 96 | 3 | 24.94 (24.43–25.09) | 25.17 (24.79–25.27) | 25.25 (25.11–25.36) |
| Bonsai 2 9B PQ2_0 | 64 | 3 | 13.59 (13.01–13.62) | 13.74 (13.60–14.33) | 13.70 (13.47–13.74) |
| Qwen 3.5 0.8B M-TS Q4_K_M | 64 | 2 | 59.11 (59.09–59.13) | 58.03 (57.27–58.78) | 58.74 (58.72–58.76) |
| Bonsai 2.5 27B PTQ1_0 | 16 | 1 | 2.62 | 2.62 | 2.63 |

On 4B, median first-token time was 0.86 s for the reference and two-halves
R8, and 0.93 s for R16. On 9B the corresponding values were 1.65, 1.63 and
1.73 s. Peak RSS medians differed by less than 1 MiB on both models.

## Fewer workers

Two alternating sets per configuration generated 128 greedy Mars tokens on
Bonsai 2 2B. Each set produced identical output across all three builds.

| Workers | Reference tok/s | R8 with two halves | R16 | Median first token in the same order |
| ---: | ---: | ---: | ---: | --- |
| 1 | 35.80 (35.79–35.81) | 33.39 (33.32–33.47) | 35.29 (34.83–35.75) | 1.02, 1.03, 1.10 s |
| 2 | 52.16 (52.08–52.24) | 50.41 (50.26–50.55) | 51.21 (51.04–51.38) | 0.56, 0.56, 0.61 s |

Discard the follow-up prototypes. The two-halves R8 kernel improved copy and
gave small gains on 4B and 9B. It slowed the main 2B story and repetition.
R16 also slowed those 2B workloads and increased first-token latency.
