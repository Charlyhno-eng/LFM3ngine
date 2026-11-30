# LFM3 vocabulary shortlisting and attention cache

The comparison starts from the `f1d9567` version, with a 2-bit projection in 256-weight
blocks. It presets 2,048 tokens of vocabulary and recalculates their scores with Q6_K
weights.

## Benchmark setup

Trials use the GGUF LFM3 1.7B Q4_K_M on the Intel Core i7-1195G7 on Linux, on the
sector. Binaries use llama.cpp b11960 and GCC 13.3 in Release with native instructions.
The benchmark generates natural four thread responses with the default sampler and
cached GGUF pages. The measurements are sequential. The benchmark measures the throughput
after the first token. GNU `time` measures total time and the resident memory peak.
Outputs are compared by SHA-256 for each set and seed.

## 2-bit projection product tables

Each activation position is used for the 128,000 entries in the vocabulary. The
prototype precalculates the possible amounts for each group of four activation values,
then processes 16 vocabulary entries in parallel with AVX-512 VBMI and VNNI. It
maintains the levels and scale factors of the 2-bit projection as well as the 2,048
candidates verified in Q6_K. It uses an additional table for amounts that exceed one
byte. The 16,384 entire scalar products tested correspond to the reference calculation,
including for extreme activations. The order of floating operations changes.

A first trial at 112 tokens gives +1.41% in the median on three instructions (+1.06 % to
+1.53%). The profiling on the Linux explanation measures 2.75 → 2.61 ms per step for the
approximate calculation and selection. Of six responses of 192 tokens, the median gain
of the prototype goes down to +0.55%, with variations from -11.09 % to +7.53%. The nine
pairs give the same answers.

The version compiled in the repository has been subjected to six other pairs in the
default context of 4,096 tokens. Each response counts 192 tokens. The order of binary
alternates from one set to another.

| Answer | Reference, tok/s | Table of products, tok/s | Change |
| --- | ---: | ---: | ---: |
| Eviction of memory pages under Linux | 27.63 | 26.86 | −2.79 % |
| Watchmaker and Lighthouse Story | 27.71 | 27.50 | −0.76 % |
| Python and SQLite Task Queue | 25.11 | 29.11 | +15.93 % |
| Diagnosis of heat loss in a house | 30.94 | 26.99 | −12.77 % |
| Ring buffer in C11 | 24.94 | 28.42 | +13.95 % |
| Spanish story on water recovery | 28.26 | 28.14 | −0.42 % |

The six output pairs match byte for byte. The median matched rate decreases by 0.59%
and the total time increases by 0.38%. The resident memory peak remains less than 0.1
MiB of the reference. The reference rate varies greatly between passages. Two responses
extended to 320 tokens give 28.65 → 28.75 tok/s for the narrative (+0.35%) and 28.01 →
28.33 tok/s for code (+1.14 %), with the same texts. The product table is discarded in
view of the dispersion of the measurements.

## Projection at 1 bit

The 1 bit variant represents the sign of each weight and adjusts the amplitude to the
average of the absolute values of the block. The projection occupies 33.20 MiB instead
of 64.45 MiB. The variant with SIMD accumulation over 512 bits retains 2,048 candidates
and saves about 31 MiB of resident memory. The profiling on the Linux explanation
measures 1.28 ms per step for the calculation approach and selection, compared to 2.49
ms for the reference. On three 128 token responses, it gives the following results.

| Answer | Reference, tok/s | Projection at 1 bit, tok/s | Change |
| --- | ---: | ---: | ---: |
| Eviction of memory pages under Linux | 26.33 | 27.39 | +4.03 % |
| Watchmaker and Lighthouse Story | 27.11 | 28.78 | +6.16 % |
| Python and SQLite Task Queue | 27.96 | 28.07 | +0.39 % |

The answers correspond to byte for byte. To check the coverage beyond the text
sampled, the benchmark instrumented calculated the 128,000 Q6_K scores at each step of
three 64-token responses. It compares the top-ranked tokens with the candidates selected
by the projection before the repeat penalty. The transition to 1 bit excludes more well
ranked candidates, including by recalculating up to three times as many Q6_K scores. The
1-bit projection and mixed formats are discarded.

| Pre-selection | Candidates checked in Q6_K | Top 1 out of 192 | Top 50 out of 9,600 | Top 114 out of 21,888 |
| --- | ---: | ---: | ---: | ---: |
| 2-bit reference | 2,048 | 0 | 0 | 28 |
| 1 bit | 2,048 | 0 | 82 | 699 |
| 1 bit | 4,096 | 0 | 25 | 234 |
| 1 bit | 6,144 | 0 | 10 | 110 |
| 2 bits on the first four blocks, 1 bit on the next | 2,048 | 0 | 7 | 109 |
| 1 bit on the first four blocks, 2 bits on the next | 2,048 | 0 | 28 | 292 |

## Conversations with cache Q8_0

The prototype accumulates the values of 32 cache positions in SIMD registers. Trials use
a budget of 8,192 tokens and questions about project documents. Each response generates
192 tokens. The three pairs correspond to byte for byte.

| Answer | Reference, tok/s | Accumulation by 32 positions, tok/s | Change |
| --- | ---: | ---: | ---: |
| Handheld Guide | 27.13 | 26.99 | −0.52 % |
| Analysis of CPU optimizations | 25.26 | 25.17 | −0.36 % |
| Diagnostic guide | 26.21 | 26.14 | −0.27 % |

The prototype is discarded. Of these three pairs, the total time ranges from +0.08 to
+0.76 s and the resident memory peak varies from -0.39 to -0.01 MiB.

## Other projection tests

| Variant | Median paired deviation | Decision |
| --- | ---: | --- |
| Pre-selection at 1 bit, then 2-bit rescoring of 8,192 candidates | +0.43% on three pairs | Dropped |
| Projection at 1 bit per 128-weight blocks, 4,096 candidates | -0.33% on three pairs | Dropped |
| Shorter SIMD reduction of whole sums | +0.44% out of six pairs | Differenced from -7.15% to +6.56% |
| SIMD reduction and aligned activations | +0.62% of six pairs | Differenced from -7.51% to +19.31 per cent |

The three-pair tests use 112 tokens per response. Six-pair trials use 192. All reproduce
the text of their reference. The product table, the 1-bit formats and the accumulation
of the attention cache remain prototypes. The two previous wins, the 2-bit vocabulary
projection and the 256-weight blocks, remain activated with the basic command.

The scripts, prototypes and raw results of this campaign are in `/tmp/mini-lfm3-more/`.
