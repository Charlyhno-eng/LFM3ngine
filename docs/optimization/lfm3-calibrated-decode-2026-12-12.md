# Prompt-calibrated mixed precision on CPU

The [32-weight version](lfm3-wide-decode-2026-12-12.md) supersedes this implementation.

## Decision and implementation

Use the normal launcher. The previous experimental environment switch
has been removed. The existing model, instruction set and four-worker
checks gate the accelerated path. The GGUF and prompt batch computations
stay unchanged. Conversion runs when the first prompt reaches each
eligible matrix. The terminal welcome screen does no extra work.

Keep blocks 0 and 23, attention keys and values and short-convolution
output matrices at their original precision. The other 99 internal
matrices use the [three-bit tile](lfm3-q3-decode-2026-12-12.md) with
529.375 MiB of extra storage, down from 611.625 MiB. The vocabulary
projection and KV cache keep their existing formats.

For each input channel, sum the squared activations in the first batch.
Add 10% of the mean channel sum and take the square root to obtain a
weight for the error metric. Use uniform weights for a single vector
or unsupported input layout. For each group of 16 coefficients, test
the six adjacent encoded scale magnitudes from two below to three above
the rounded maximum absolute value divided by four. Try both signs and
minimize weighted squared error after rounding and clipping. The scales
are exactly representable in the tile. The prompt influences the copy
used for later turns. Resetting the conversation discards this copy.

## Next-token checks

Use the [previous full-logit scoring protocol](lfm3-q3-decode-2026-12-12.md#quality).
Each file supplies its first 256 tokens as a fixed continuation. Each
begins a separate conversation with the same instruction. The original
pair informed the choice of method. The additional pair uses
`docs/architecture.md` at `9edbc31` and the local Debian
`/usr/share/common-licenses/GPL-3`. Each table entry gives correct top-1
predictions and perplexity. Lower perplexity means better assigned
probability on average.

| Sample | Original projections | Previous fast mode | New default |
| --- | ---: | ---: | ---: |
| Linux guide | 89 / 31.83 | 88 / 39.90 | 93 / 35.73 |
| C sampler | 164 / 5.87 | 143 / 7.24 | 163 / 6.46 |
| Original 512 tokens | 49.4% / 13.67 | 45.1% / 17.00 | 50.0% / 15.19 |
| Architecture | 128 / 17.08 | 125 / 20.67 | 124 / 19.14 |
| GPL v3 | 137 / 8.11 | 116 / 13.59 | 127 / 11.98 |
| Additional 512 tokens | 51.8% / 11.77 | 47.1% / 16.76 | 49.0% / 15.14 |
| All 1,024 tokens | 50.6% / 12.68 | 46.1% / 16.88 | 49.5% / 15.17 |

On the original pair, scale search with protected matrices and uniform
weights gave 235 hits and perplexity 16.04. Activation weighting without
protected matrices gave 248 hits and 15.82. Combining them gave 256 hits
and 15.19. These short samples do not establish factual accuracy or
equivalence to the original model. Perplexity remains about 20% higher
than the original projections across all four files.

## Decode throughput

Native Release, GCC 13.3, llama.cpp b11960, i7-1195G7, CPUs 0–3, four
workers, warm LFM3 1.7B Q4_K_M, 32,000-token Q8_0 context, seed 412,
default sampler. Repeat the [five short prompts and two long turns](lfm3-q3-decode-2026-12-12.md#measurements)
with the saved pre-calibration binary using original internal projections
and the new default benchmark. Both use the same progressive vocabulary
scan. Alternate which runs first by prompt, starting with original on
Linux. Each rate excludes the first token of a 144-token response.

| Reply | Original tok/s | New tok/s | Change |
| --- | ---: | ---: | ---: |
| Linux | 30.95 | 37.32 | +20.6% |
| C11 | 30.77 | 39.34 | +27.9% |
| Fiction | 31.42 | 38.06 | +21.1% |
| French | 31.03 | 37.74 | +21.6% |
| Chinese | 30.88 | 37.44 | +21.2% |
| Handbook, 6,921 positions | 28.58 | 34.01 | +19.0% |
| Follow-up, 7,090 positions | 28.64 | 33.65 | +17.5% |
| Short | 31.01 | 37.97 | +22.4% |
| Long | 28.61 | 33.83 | +18.2% |
| Overall | 30.28 | 36.68 | +21.1% |

On short prompts the first token took 0.44–0.50 s with the original
projections and 2.55–2.60 s with calibration. Linux peak RSS rose from
1,212,592 to 1,754,412 KiB. Process time rose from 5.30 to 6.65 s.
The long conversation took 40.14 and 40.65 s, including 29.61 and
31.63 s to the first token. Follow-up latency was 0.33 and 0.34 s.
A higher decode rate does not guarantee a quicker first reply.

All seven replies changed. For example, the French response incorrectly
described renewable gas as the energy source for heat pumps in general.
This error was absent from the reference answer. The next-token tests
cannot rule out factual regressions.

Repeating the long conversation with original projections first gave
28.69→32.66 and 28.12→33.59 tok/s. Total process time was 40.18→40.60 s.
Both builds reproduced their respective replies. Pooling both orders
gives 28.51→33.47 tok/s (+17.4%) on long context. Across nine replies
per build, dividing 1,287 token intervals by their combined decode time
gives **29.84→35.83 tok/s (+20.0%)**. This meets the overall target
with little margin. The previous all-three-bit experiment measured
36.56 tok/s in a separate series.

## Checks

The final instrumented build reproduced all four candidate score logs.
The scalar dot-product check with representable weights passed under
address and undefined-behavior sanitizers. Ten-token Linux samples at
one, two and three workers matched the original outputs. In a normal
piped launch, RSS dropped from 1,712.4 to 1,157.6 MiB after `/new`
and to 5.3 MiB after `/unload`. Calibration ran again after reset.

One-word smoke tests also exposed a quality issue. With seed 412,
“What is the capital of Italy? Reply in one word.” produced “RomeRome”
in both builds. Replacing Italy with Japan gave “Tokyo” with original
projections and “TokyoTokyo” with calibration. These smoke tests were
excluded from the throughput comparison.
