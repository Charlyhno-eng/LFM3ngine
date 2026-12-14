# Mixed input precision, paired codes and sparse VNNI

Use the corrected cache at 5ca073e, the warm LFM3 1.7B Q4_K_M
GGUF and the [benchmark conditions and three prompts](lfm3-packed-weights-2026-12-13.md#conditions)
with a 128-token cap. Run LFM3ngine-bench with the explicit model,
32,768 context capacity, seed 412 and four workers on CPUs 0–3 of the
i7-1195G7. Occupancy starts at 111, 107 and 5,040 positions. The
experiments affect only the temporary CPU decode cache for layers
1–23. Batched prefill uses the original weights.

## Hybrid

Rank input channels in each matrix by first-batch energy. Reorder
the dequantized weights, importance and mean before packing. Give
the quieter half of the inputs the [two-bit grid](lfm3-ffn-compression-2026-12-13.md#two-bits-per-weight-with-finer-scales)
with a scale per 16 and the other half the default three-bit grid
with a scale per 32. Store the two sets consecutively and retain
the permutation. Gather activations in this order and quantize them
to Q8_K, reconstructing float values first for fused SwiGLU. Add
the two matvec results with a single combined bias. Keep the 1.02 gain.
This costs 2.875 bits per weight including scales, saving 16.17 MiB
per projection family before index storage. Sorting also changes
which weights and activations share a scale.

## Paired codes

Pair inputs i and i+16 within each 32-weight group. Start with six
levels per weight (±1, ±3, ±5). Remove the four pairs with both
magnitudes at five. This leaves 32 pairs, encoded in five bits.
When both round to the outer level, clip the component with the lower
increase in weighted squared error. Fit the shared scale by testing
eleven magnitudes centered on the rounded maximum absolute weight
divided by five. Retain the damped mean correction and 1.02 gain.
Store 128 bytes of low nibbles, 32 bytes of masks and 16 bytes of
scales per tile. AVX-512 VBMI byte permutations retrieve both
components from a 64-byte table. VNNI accumulates the unsigned codes
with five times the activation sum subtracted. Total cost is 2.75
bits per weight including scales, saving 21.56 MiB per family.

## Fixed-text screening

Use the [full-logit protocol](lfm3-correction-2026-12-12.md#method)
with 256 tokens each from the Linux guide and C sampler. Compare
top-choice counts and pooled perplexity. The screen measures
prediction on these excerpts only. Some scoring processes overlapped.
All throughput runs were separate from scoring and from one another.

| Trial | Linux hits | C hits | Total / 512 | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| Corrected baseline | 95 | 154 | 249 | 14.82 |
| Hybrid gate | 89 | 151 | 240 | 16.40 |
| Hybrid gate and up | 85 | 148 | 233 | 17.21 |
| Hybrid down | 90 | 148 | 238 | 16.19 |
| Paired gate | 91 | 152 | 243 | 16.57 |
| Paired gate and up | 84 | 153 | 237 | 17.29 |

Compared with [two-bit gates](lfm3-ffn-compression-2026-12-13.md),
paired gates lowered perplexity from 17.78 to 16.57 but lost three
hits. The French paired reply used “lazy heat” as the name of a
surface effect. The hybrid down reply misspelled Marseille.

## Throughput

Time the lowest perplexity hybrid and highest top-1 paired variants.
For each prompt use baseline, hybrid down, paired gate, paired gate,
hybrid down, baseline. Divide the total number of decode intervals
by their total time reconstructed from the printed rates. First-token
latency and wall time are means in seconds. Peak RSS is in KiB.

| Prompt | Variant | tok/s | Change | First token | Wall | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| French | Baseline | 39.34 | — | 2.40 | 5.85 | 1,744,092 |
| French | Hybrid down | 39.05 | −0.74% | 2.48 | 5.96 | 1,726,600 |
| French | Paired gate | 39.59 | +0.63% | 2.39 | 5.82 | 1,720,504 |
| C | Baseline | 39.80 | — | 2.44 | 5.86 | 1,741,468 |
| C | Hybrid down | 41.02 | +3.05% | 2.52 | 5.82 | 1,725,832 |
| C | Paired gate | 41.11 | +3.28% | 2.38 | 5.68 | 1,719,484 |
| GPL | Baseline | 37.32 | — | 22.43 | 26.05 | 1,882,248 |
| GPL | Hybrid down | 37.21 | −0.31% | 22.43 | 26.06 | 1,866,504 |
| GPL | Paired gate | 37.80 | +1.27% | 22.25 | 25.82 | 1,860,380 |
| Pooled | Baseline | 38.79 | — | | | |
| Pooled | Hybrid down | 39.03 | +0.61% | | | |
| Pooled | Paired gate | 39.45 | +1.70% | | | |

Each variant contributes 762 intervals. The two French paired runs
gave 37.74 and 41.62 tok/s, versus 38.31 and 40.42 for baseline.
Such variation limits confidence in small speed changes.

## Sparse VNNI

Keep three-bit weights across all cached down projections. Sort the
7,680 input channels as in Hybrid and transpose the tile layout
within each worker. Each group of 32 consecutive activations now
addresses 32 consecutive tiles covering all 512 local outputs. At
each step, calculate the squared norm per group from Q8_K activations
and skip groups below a quarter of the average group energy for this
projection. Keep GFNI and VNNI and accumulate directly into 32 vectors
of FP32 output, applying the activation scale per tile. The unchanged
mean correction still includes all groups. Use threshold zero to
isolate the effects of sorting, requantization and accumulation order.

On Linux and C, the zero-threshold control scored 89 and 156 hits
(245/512, perplexity 14.69). With skipping enabled, the corresponding
results were 84 and 149 (233/512, 15.44). Of 1,407,600 groups per
text, 132,292 and 105,931 were skipped. These accounted for 1.62%
and 1.33% of energy, averaged over projections and steps. Small
activation energy did not guarantee preservation of predictions.

Use a separate baseline, sparse, sparse, baseline sequence. Pool
508 intervals per variant across both prompts. The French sparse
reply likened heat retention to a mirror effect.

| Prompt | Base tok/s | Sparse tok/s | Change | First token | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| French | 40.24 | 39.11 | −2.81% | 2.43 / 2.50 | 5.80 / 5.96 | 1,743,880 / 1,748,984 |
| C | 40.67 | 40.53 | −0.33% | 2.47 / 2.53 | 5.82 / 5.88 | 1,741,412 / 1,748,312 |
| Pooled | 40.45 | 39.81 | −1.60% | | | |

Stop before long-context tests for this variant given both regressions.

## Decision

Extend paired gates to the architecture guide and GPL excerpts. They
score 127 and 124 hits compared with 128 and 126 for baseline. Across
the four 256-token continuations that gives 494 versus 503 hits and
perplexity 16.10 versus 14.84 (+8.5%). The observed 1.70% throughput
gain comes with a 0.88 percentage point decline in top-1 accuracy.

Discard all three prototypes. None approached 20% on any prompt.
Retain the corrected three-bit cache. After removing the experiments
the rebuilt benchmark matched the starting executable byte for byte.
