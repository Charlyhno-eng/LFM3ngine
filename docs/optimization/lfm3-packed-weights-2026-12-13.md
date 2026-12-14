# Testing denser weights and cheaper three-bit unpacking

The target was at least 20% faster single-conversation decode in each
context range, relative to the [corrected cache](lfm3-correction-2026-12-12.md)
at 5ca073e, while retaining answer quality.

## Conditions

Warm LFM3 1.7B Q4_K_M GGUF, Core i7-1195G7, native Release,
LFM3ngine-bench with four workers pinned to CPUs 0–3, 32,768 context
capacity, seed 412, default sampling and 144 tokens per reply. Each
process starts a fresh conversation. The position counts include the
chat template. Use these prompts in order.

1. Explique pourquoi certaines villes sont plus chaudes que la campagne en été, avec des exemples.
2. Write a C function to merge two sorted lists and explain the memory ownership.
3. The first 23,000 bytes of /usr/share/common-licenses/GPL-3, a newline
   and “Explain the main responsibilities of a distributor under this license.”

## Three-bit layout

Retain the correction, signed scales, matrix selection, code values and
accumulation order. Replace the two 64-byte low-bit vectors and eight
64-bit masks with three 64-byte vectors. Each byte holds two complete
three-bit codes. Store the low two bits of groups six and seven in the
spare bits of vectors zero and one and both high bits in vector two.
Six GFNI operations extract complete groups. Four more plus two ORs
recover the last two groups. Each tile still occupies 208 bytes.

For each prompt run baseline, candidate, candidate, baseline. Pool 143
decode intervals per reply by dividing total intervals by total decode
time, using the rates printed by the benchmark. TTFT and wall times
are means in seconds and RSS is the maximum in KiB. Each pair of
columns or values gives baseline then candidate.

| Prompt | Positions | Baseline tok/s | Candidate tok/s | Change | TTFT | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| French | 111 | 49.88 | 48.10 | −3.57% | 2.37 / 2.27 | 5.43 / 5.44 | 1,744,248 / 1,744,124 |
| C | 107 | 48.07 | 50.75 | +5.58% | 2.53 / 2.34 | 5.70 / 5.35 | 1,741,820 / 1,741,528 |
| GPL | 5,040 | 45.23 | 45.59 | +0.81% | 20.92 / 21.00 | 24.28 / 24.34 | 1,882,516 / 1,882,168 |

All four replies per prompt were byte-identical excluding timing lines.
Across 858 decode intervals per build, throughput rose from 47.65 to
48.06 tok/s (+0.86%). With just two runs per build per prompt and
individual French candidate rates of 46.16 and 50.21 tok/s, the pooled
difference is too small to establish a benefit.

The layout did not give a consistent speedup. In a separate French
screen, moving all scale bytes behind eight tiles and aligning the
allocation to 64 bytes gave 47.07 and 48.21 tok/s versus 47.96 and
49.37 for baseline. A software prefetch screen was interrupted and
included a competing inference process. Exclude it from comparisons.

## Two-bit weights

Keep the same 32-weight groups and protected projections. Remove the
64-byte high-bit plane. This reduces each 512-weight tile to 144 bytes
(2.25 bits per weight including scales). Fit levels −3, −1, 1, 3 with
the same input energy weighting and mean correction. Search ten scale
magnitudes around the maximum absolute weight divided by three, from
five steps below through four above. Double the unsigned two-bit codes
and subtract three times the activation sum in the integer dot product.

A preliminary French pair ran baseline then two-bit, followed by C in
reverse order. The French rate rose from 45.44 to 60.69 tok/s, but
the reply degenerated into repeated Markdown markers. The C rate rose
from 49.38 to 63.72 tok/s, but the reply gave an invalid signature and
switched to Python. These failed replies are excluded from throughput
claims. Stop timing this variant before long contexts.

Use the [full-logit protocol](lfm3-q3-decode-2026-12-12.md#quality)
in temporary benchmark builds with the same model and worker settings.
Score 256 fixed next tokens per file from 9edbc31. Pool negative log
likelihood before exponentiating. These samples test prediction quality
on project text only.

| Text | Baseline hits | Two-bit hits | Baseline perplexity | Two-bit perplexity |
| --- | ---: | ---: | ---: | ---: |
| Linux | 95 | 45 | 33.49 | 182.96 |
| C sampler | 154 | 75 | 6.56 | 64.71 |
| Combined | 249 | 120 | 14.82 | 108.81 |

Reject both changes. The two-bit search loses over half of baseline
top-1 hits. The three-bit layout preserves the sampled replies but
misses the throughput target in every tested context.
