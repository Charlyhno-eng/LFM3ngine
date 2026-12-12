# Sharing a scale across 32 weights

## Implementation

The [previous calibrated cache](lfm3-calibrated-decode-2026-12-12.md)
used 112 bytes per 16 rows and 16 inputs. Two consecutive input groups
now share a signed scale per row. The 16 × 32 tile uses 128 bytes for
the low bits, 64 for the high bits and 16 for scales. This takes 208
bytes instead of 224 for the same 512 weights, or 3.25 bits per weight.
The VNNI accumulator subtracts four times the sum of both Q8_K groups
and applies the scale after eight dot products.

Keep the first layer, attention keys and values and short-convolution
output projections at original precision. Include the three feed-forward
projections and short-convolution input of layer 23. The 103 eligible
matrices take 514.72 MiB versus 529.38 MiB for the previous 99. Fit each
group using the first prompt and nine nearby magnitudes (five below the
rounded max/4 through three above), each with both signs. The wider
search allows more clipping when a group contains a large outlier.
The four-worker CPU checks, conversation lifetime, vocabulary scoring,
prompt batches, GGUF, sampler and default command are unchanged.

## Screening

On Linux and C11, 2 MiB alignment with MADV_HUGEPAGE for the previous
cache gave 36.04 and 35.49 tok/s versus 36.75 and 36.19. Discarded.
The following trials use the [fixed full-logit scoring protocol](lfm3-q3-decode-2026-12-12.md#quality)
on 256 tokens each from the Linux guide and C sampler at 9edbc31.
Higher top-1 and lower perplexity are better.

| Trial | Hits / 512 | Perplexity |
| --- | ---: | ---: |
| Original internal projections | 253 | 13.67 |
| Previous 16-weight groups | 256 | 15.19 |
| 32 weights, same exclusions and six magnitudes | 249 | 15.85 |
| 32 weights, protect only attention K/V, seven magnitudes | 243 | 16.23 |
| 16 weights, four-bit scale index into a per-matrix table | 206 | 30.56 |
| 32 weights, first layer, K/V and convolution outputs protected, nine magnitudes | 252 | 15.84 |

The table trial estimated each matrix's typical magnitude from 128 blocks.
Eight scale magnitudes and both signs gave poor coverage. Discard it.
Two overlapping exploratory timing runs were excluded. All reported
throughput comparisons use separate processes run one at a time.

## Quality checks

| Fixed continuation | Original hits / PPL | Previous hits / PPL | New hits / PPL |
| --- | ---: | ---: | ---: |
| Linux guide | 89 / 31.83 | 93 / 35.73 | 95 / 35.34 |
| C sampler | 164 / 5.87 | 163 / 6.46 | 157 / 7.10 |
| Architecture | 128 / 17.08 | 124 / 19.14 | 122 / 19.64 |
| GPL v3 | 137 / 8.11 | 127 / 11.98 | 131 / 12.90 |
| All 1,024 | 518 / 12.68 | 507 / 15.17 | 505 / 15.88 |

These are predictions of the next token in fixed text. Factual and code
quality can change despite similar hit rates. For instance, the new C11
sample returned the address of a local buffer structure. The French
answer said that a heat pump compresses cooled air where the compressor
normally acts on refrigerant.

## Throughput

Warm LFM3 1.7B Q4_K_M, i7-1195G7, native GCC 13.3 Release, llama.cpp
b11960, four workers pinned to CPUs 0–3, Q8_0 KV, 32,000 context,
seed 412, default sampling, 144 tokens per reply. Use the same
[five short prompts and two long turns](lfm3-q3-decode-2026-12-12.md#measurements).
Original and previous are saved binaries with the same progressive
vocabulary reads. Original uses the GGUF internal projections. Previous
uses the 16-weight cache. Alternate original/new/previous and
previous/new/original by prompt. Linux was rerun as a complete trio
after a failed launch. Divide total intervals by total decode time
excluding first tokens. Rates are in tokens per second.

| Reply | Original | Previous | New | vs original | vs previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linux | 29.72 | 37.74 | 40.57 | +36.5% | +7.5% |
| C11 | 31.47 | 37.36 | 42.08 | +33.7% | +12.6% |
| Fiction | 31.43 | 36.24 | 39.95 | +27.1% | +10.2% |
| French | 30.49 | 35.98 | 40.05 | +31.4% | +11.3% |
| Chinese | 31.35 | 37.74 | 40.62 | +29.6% | +7.6% |
| Handbook, 6,921 positions | 28.60 | 33.49 | 36.52 | +27.7% | +9.0% |
| Follow-up, 7,090 positions | 28.55 | 33.35 | 36.03 | +26.2% | +8.0% |
| Short | 30.88 | 37.00 | 40.64 | +31.6% | +9.8% |
| Long | 28.57 | 33.42 | 36.27 | +26.9% | +8.5% |
| First seven | 30.18 | 35.90 | 39.29 | +30.2% | +9.4% |
| Handbook second | 28.56 | 34.17 | 36.51 | +27.8% | +6.8% |
| Follow-up second | 28.67 | 34.22 | 36.44 | +27.1% | +6.5% |
| Pooled long | 28.59 | 33.80 | 36.37 | +27.2% | +7.6% |
| Overall | 29.82 | 35.51 | 38.63 | +29.5% | +8.8% |

The second long conversation reverses the order, running original,
new and previous. The nine-reply total weights each of the 1,287
decode intervals equally. Neither aggregate represents all workloads.

On Linux, process time in original / previous / new order was
5.44 / 6.59 / 5.97 s. TTFT was 0.45 / 2.58 / 2.24 s, with peak RSS
1,212,512 / 1,754,608 / 1,739,332 KiB. Short first replies can take
longer than with the original projections even at higher decode speed.
The first long conversation took 39.79 / 40.76 / 40.02 s, with TTFT
29.25 / 31.64 / 31.57 s and follow-up TTFT 0.33 / 0.34 / 0.33 s.

## Verification

The final instrumented build reproduced the four score totals. A scalar
reference for two blocks of representable weights and signed byte inputs
matched the SIMD kernel under address and undefined-behavior sanitizers.
The rebuilt normal launcher handled a piped question, reset, another
question and unload. Loaded RSS was 1,697.8 MiB. The one-word capital
smoke tests produced “LisbonLisbon” and “RomeRome”. The [previous
version](lfm3-calibrated-decode-2026-12-12.md#checks) also exhibited
duplication. Neither smoke test contributes to any throughput claim.
