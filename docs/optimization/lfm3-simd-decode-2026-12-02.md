# CPU decode follow-up with packed vocabulary tiles and vector softmax

The reference is commit `f88971b`, including the existing double-precision
four-head softmax. The only model is LFM3 1.7B Q4_K_M. The tests use
`LFM3ngine-bench`, llama.cpp b11960 and GCC 13.3 native Release on a
mains-powered Intel Core i7-1195G7 with Linux Mint 22 and kernel 6.8.0-147.
Four threads run on physical cores 0–3. One inference process runs at a time
with the GGUF already in the page cache.

Each comparison uses the default chat sampler, the same prompt and seed for
both builds, and alternates the order of the builds over cases. The context
budget is 32,000 tokens, with a separate 4,096-token F16 control.
Reported rates exclude the first token. Changes are medians of the percentage
change within each pair. The first-token delay and peak resident memory from
GNU time are recorded separately. Transcripts are compared byte for byte.

The short A/A control compares the same production executable against itself
on the four 192-token holdout prompts. The paired deviations are +1.25%,
−1.73%, +1.43% and +0.16%. The reference and duplicate medians are 30.50
and 30.47 tok/s. All four outputs match byte for byte. The spread sets the
scale of run-to-run variation on these short measurements.

## Research and implementations

Cerebras describes keeping weight placement fixed and passing intermediate
results through layer stages. Together AI describes optimizing kernels for the
hardware's memory and execution pipeline. The CPU experiments here keep the
model's original Q4_K_M file and change where the existing multiplication,
screening and attention operations run on the CPU. The AI-PC inference paper
explores low-bit CPU microkernel layout, and RLIBM studies parallel polynomial
evaluation for elementary functions. [Cerebras](https://www.cerebras.ai/blog/how-we-deploy-trillion-parameter-frontier-models-on-cerebras) · [Together AI](https://www.together.ai/guides/best-practices-to-accelerate-inference-for-large-scale-production-workloads) · [AI-PC inference paper](https://arxiv.org/abs/2508.06753) · [RLIBM polynomial evaluation](https://people.cs.rutgers.edu/~sn349/papers/cgo-2023-rlibm.pdf)

| Variant | Operation tested |
| --- | --- |
| Four vocabulary rows per SIMD tile | Transpose the existing 2-bit weights into tiles with one 128-bit lane per row. Preserve storage size, the four floating-point reduction lanes per row and the order in which the shortlist considers rows. |
| Four rows with independent dot-product accumulators | Give each packed weight plane a separate integer VNNI accumulator, then combine the integer sums before applying the existing floating-point scales. |
| Q6_K prefetch, six rows ahead | Prefetch every fourth cache line of the Q6_K shortlist row six entries ahead in heap order. |
| Q6_K prefetch in groups of four | Prefetch the first line of four shortlisted rows, then score those four rows in their original heap order. |
| Degree-seven exponential | Use a double-precision Chebyshev interpolant on the reduced interval. The rounding-midpoint fallback stays in place. |
| Eight exponentials across two positions | Two successive cache positions share one vector exponential when neither raises the running maximum. Each head keeps its position order for sums and value accumulation. |
| Softmax specialized for unchanged maxima | Use the four-lane vector path when all four maxima stay fixed. Initial, exceptional and maximum-raising positions use the scalar per-head path. |
| Exponential with 16 intervals | Use a table of 16 powers of two and a fourth-degree polynomial with a residual of at most `log(2)/32`. The rounding-midpoint fallback stays in place. |
| Shared activation for two FFN projections | Quantize the shared activation once for adjacent gate and up projections and share the queue for their final weight rows. |

## Vocabulary projection

The initial prompts ask for a Python and SQLite job queue, a Linux memory
explanation in French, and the opening scene of a story. They use seeds 52,
2026 and 711 and a cap of 144 generated tokens. All 12 paired answers match
byte for byte.

| Variant | Reference → prototype, tok/s | Paired median (range) |
| --- | ---: | ---: |
| Four rows per SIMD tile | 29.25 → 29.85 | −0.03% (−0.43% to +3.48%) |
| Four rows with independent accumulators | 29.71 → 30.09 | +1.28% (−0.84% to +2.60%) |
| Q6_K prefetch, six rows ahead | 30.38 → 30.41 | −0.20% (−0.97% to +0.10%) |
| Q6_K prefetch in groups of four | 30.17 → 30.64 | +2.32% (−0.49% to +2.38%) |

The holdout uses four fresh short questions with a 192-token cap. They cover
a C11 ring buffer, a fictional train journey, a PostgreSQL migration and a
home heat-loss diagnosis. Two further histories contain 3,200 and 8,300
characters of reports with a follow-up, capped at 144 tokens per answer. The
F16 cache control asks about Linux page reclaim.

| Variant and workload | Reference → prototype, tok/s | Paired median (range) | Faster turns |
| --- | ---: | ---: | ---: |
| Independent accumulators, short | 29.70 → 29.84 | −0.34% (−2.86% to +1.69%) | 1/4 |
| Independent accumulators, intermediate | 29.85 → 29.75 | +0.17% (−3.04% to +0.46%) | 3/4 |
| Independent accumulators, F16 control | 30.53 → 30.33 | −0.66% | 0/1 |
| Q6_K prefetch in groups of four, short | 30.00 → 29.98 | +0.16% (−1.05% to +1.81%) | 2/4 |
| Q6_K prefetch in groups of four, intermediate | 29.44 → 29.56 | +0.54% (−1.78% to +1.60%) | 3/4 |
| Q6_K prefetch in groups of four, F16 control | 30.11 → 30.18 | +0.23% | 1/1 |

All 18 holdout answers match byte for byte. Peak RSS differs by up to 376 KiB.
The best initial gains fail to repeat on the new prompts. The four vocabulary
variants were discarded.

## Q8_0 decode attention

The first long history begins with an inventory entry followed by up to 20,500
characters of reports. The first request asks for an audit protocol. The
follow-up asks for the exact entry code, temperature threshold and audit date.
The seed is 2026 and the cap is 144 tokens per answer. All eight paired answers
match byte for byte.

| Variant | First turn, tok/s | Follow-up, tok/s | Paired median |
| --- | ---: | ---: | ---: |
| Degree-seven exponential | 27.49 → 28.16 | 28.03 → 28.45 | +1.97% |
| Eight exponentials across two positions | 27.84 → 28.51 | 27.93 → 28.29 | +1.85% |
| Softmax specialized for unchanged maxima | 28.18 → 28.04 | 27.90 → 28.04 | +0.00% |
| Exponential with 16 intervals | 28.01 → 28.06 | 28.14 → 28.14 | +0.09% |

The degree-seven four-lane exponential, the eight-lane exponential and the
16-interval exponential each match glibc 2.39 `expf` bit for bit over all
1,117,782,017 float inputs from −80 through negative zero, inclusive. The
unchanged-maxima variant uses the same four-lane exponential. This isolates
the approximation from changes in the attention loop and the machine's
throughput variability. The unchanged-maxima and lookup-table variants
were discarded after the first comparison.

The second long history uses up to 36,200 characters of reports and seed
711. The request asks to compare two approaches in the reports, then uses
the inventory entry at the beginning of the history to build a checklist.
The cap remains 144 tokens per answer. The reference and candidate start in
opposite orders for the two variants.

| Variant | First turn, tok/s | Follow-up, tok/s | Paired median |
| --- | ---: | ---: | ---: |
| Degree-seven exponential | 26.17 → 26.38 (+0.80%) | 26.48 → 26.04 (−1.66%) | −0.43% |
| Eight exponentials across two positions | 26.21 → 27.19 (+3.74%) | 26.38 → 27.20 (+3.11%) | +3.42% |

All four answers match byte for byte. The degree-seven exponential alone
was discarded. Pairing positions advances to the production checks.

The production version keeps the reference four-lane softmax for positions
that cannot be paired. Pairing uses the existing wide-softmax dispatch at
4,096 cached positions or more, on glibc builds with AVX-512VL and FMA and
round-to-nearest mode. Both positions must lie in the same tile, have active
keys, leave every running maximum unchanged, and give arguments in
`(-80, 0]`. Near a float rounding midpoint, the affected lanes use system
`expf`. The two contributions to each sum and value vector follow the same
order as in the reference.

A separate correctness audit verifies 1,296 combinations of cache length,
number of KV heads, mask pattern, range and floating-point mode. The
reference and production kernels produce identical partial maxima, sums
and value accumulators bit for bit. The masks cover absent, zero,
trailing exclusions, exclusions inside the slice and finite bias. The
rounding and flush-to-zero tests also exercise the fallback.

The final CMake build repeats both long histories in reverse run order.
Short and intermediate checks use the same executable.

| Production check | Reference → production, tok/s | Paired change (range) |
| --- | ---: | ---: |
| Four short turns | 30.41 → 30.52 | +0.84% (−0.52% to +1.98%) |
| Two intermediate turns | 29.11 → 29.23 | +0.44% (−1.89% to +2.77%) |
| F16 control | 30.67 → 30.62 | −0.16% |
| Audit history, first turn | 28.14 → 28.59 | +1.60% |
| Audit history, follow-up | 27.72 → 28.48 | +2.74% |
| Audit history, median | 27.93 → 28.54 | +2.17% |
| Longer history, first turn | 26.12 → 27.23 | +4.25% |
| Longer history, follow-up | 26.22 → 26.63 | +1.56% |
| Longer history, median | 26.17 → 26.93 | +2.91% |

All eleven answers match byte for byte. The first token arrives at 25.50 s
versus 25.54 s on the audit history and 48.88 s versus 48.90 s on the longer
history. Across the eleven checks, peak RSS changes range from −324 to
+360 KiB. The benchmark text reported by GNU `size` grows by 2,864 bytes
and the data and bss sizes are identical.

On the home heat-loss question, one provisional build measured 30.37 →
28.99 tok/s (−4.54%). The production build measured 30.53 → 30.70 tok/s
(+0.56%), then 29.42 → 29.86 tok/s (+1.50%) with the run order reversed.
The same prompt's A/A control was +0.16%.

A smoke test of the terminal binary with redirected input and no command-line
arguments verifies deferred model loading, reuse of the Q8_0 history and recall
of the inventory code and temperature across two turns. Pairing is retained
after all four long-history turns improved in both the prototype and final
build.

## Parallel gate and up projections

The FFN prototype calls the existing Q4_K or Q6_K row kernels for two
independent projections. It retains a contiguous seven-eighths prefix per
worker and shares one tail queue between the two matrices. An instrumented
eight-token run counts 169 fused pairs, confirming that the graph reaches
the new path. The throughput test uses the uninstrumented executable.

| Initial prompt | Reference → prototype, tok/s | Paired change |
| --- | ---: | ---: |
| SQLite job queue | 29.44 → 29.78 | +1.15% |
| Linux memory explanation | 30.20 → 29.58 | −2.05% |
| Opening scene | 29.82 → 30.60 | +2.62% |

All three generated answers are identical to the reference. On the four
fresh 192-token holdout questions, the reference and candidate medians are
30.67 and 30.69 tok/s. The median paired change is −0.29% (−2.72% to +1.89%)
with two faster answers. The four outputs match byte for byte. The variant
was discarded.
