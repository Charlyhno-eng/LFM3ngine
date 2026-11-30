# Follow-up LFM3 CPU throughput experiments

The reference is the LFM3ngine engine with the Q8_K and VNNI optimizations of the
[previous prefill comparison](lfm3-prefill-decode-2026-11-30.md). The tests use the same
LFM3 1.7B Q4_K_M, llama.cpp b11960, GCC 13.3 in Native Release and four threads on the
physical cores 0 to 3 of Core i7-1195G7, on a sector. Only one process of inference
rotates at a time. The GGUF file is in page cache. The benchmark uses the cat sampler
and measures the generation rate after the first token. The resident memory peak is
measured with GNU time. The responses of the same trial are compared to the nearest
byte.

## DFlash speculative verification

The CPU prototype uses the published DFlash weights for LFM3, with the matrices
of the draft quantized in Q4_K and a Q4_K head limited to the 65,536 entries of the
draft vocabulary. The target remains the GGUF Q4_K_M of LFM3ngine. The activations
of layers 2, 12 and 23 come from the real responses of the target. The draft receives
the last activation of the prefill and those of the already generated tokens. The
proposals are evaluated on the suite actually sampled with seed 2026. The three
responses of 144 tokens are an explanation of the Linux page cache, a narrative on a
watchmaker and the Python/SQLite code. [Draft model and architecture](https://huggingface.co/Lottolabs/LFM3-1.7B-DFlash-Drafter)

A second prototype measures the cost of the verifier in `LFM3ngine-bench` by
presenting the true tokens per group. The verification includes sampling, with perfect
proposals to isolate the calculation. The two- and four-position measurements reproduce
the tokens. At eight positions, the verifier diverges in the three responses (4-12
tokens sampled different during the rereading).

| Verified positions | Tokens issued by pass estimated with DFlash | Draft, ms | Local check, ms | Projected throughput, tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.05–1.29 | 6.82–7.35 | 49.33–50.24 | 18.50–22.47 |
| 4 | 1.08–1.46 | 11.38–11.54 | 72.55–79.35 | 11.88–16.25 |
| 8 | 1.14–1.68 | 20.16–20.29 | 126.20–132.18 | 7.46–10.98 |

The throughput calculation adds the draft, the verifier and 0.41 to 0.56 ms to project and
place an activation in the draft cache. The costs of restoration after a rejection would
be added to this total. With two positions, the projection gives -21.3 to -35.7% against
28.31–28.77 tok/s of the control responses. Even with the 41.32 ms of the best grouped
verifier of the previous test, the best response capped at 26.59 tok/s in this cost
model. The draft is discarded. [Wavefront campaign and consolidated auditor](lfm3-wavefront-cpu-2026-11-28.md)

## 8,192-position decode window

The prototype limits global attention layers to 8,192 recent positions
during the generation. The prefill retains all positions and the cache remains
allocated. The context is 16,384 tokens. The first message contains project reports and
a short inventory sheet with the `AUBE-47-MICA` code and the `68.4 °C` threshold, placed
before reports. Follow-ups require this detail and then a control plan.

| Turn | Reference, tok/s | Window of 8,192, tok/s | Change |
| --- | ---: | ---: | ---: |
| Measurement plan | 23.10 | 24.44 | +5.8 % |
| Reminder of the form | 22.56 | 24.40 | +8.2 % |
| Technical monitoring | 22.32 | 24.20 | +8.4 % |

The reference returns the code and the threshold. The window produces an invented code.
The peak RSS remains close to 1,397 MiB. The window is removed.

## Prefill projection tiling

Three reports analysis requests use separate sections of 3,000, 9,100 and 10,200
characters, a limit of 64 tokens generated and seeds 2026, 2027 and 2028. The order of
variants is reversed for the second request. The reference gives 3.91, 11.89 and 12.69
seconds until the first token. The useful throughput gain is the ratio of the reference time
to the prototype time for the same input. The measured time includes the preparation of
the turn and sampling of the first token.

| Variant | Effective throughput difference per input | Paired median |
| --- | --- | ---: |
| VNNI microtiles of 12 and 4 lines, instead of 8 and 8 | −1.26 %, −1.65 %, −0.86 % | −1.26 % |
| 16-line VNNI Microtile | −2.25 %, −2.14 %, −1.55 % | −2.14 % |
| Windows with 128 weight lines and 256 activations | −1.26 %, −1.65 %, −1.93 % | −1.65 % |
| 256-line windows and 128 activations | −2.74 %, −3.18 %, −1.55 % | −2.74 % |
| Loading and transposing merged VNNI activations | −6.68 %, +1.11 %, +1.36 % | +1.11 % |
| Transposition AVX2 to write the result | −7.57 %, −0.59 %, −0.16 % | −0.59 % |

The text is identical and the RSS deviation remains less than 1 MiB for these six
variants. The three reports show no reproducible prefill gain. Token decoding uses the
existing matvec path.

## Preselection of vocabulary by groups

The prototype checks a Cauchy–Schwarz bound per group of 32 entries on eight
256-weight blocks. The 2-bit preselection projection, 2,048 candidates and their Q6_K
recalculation remain those of the current engine. Six pairs of 192 tokens natural
responses cover explanations, fiction and code. Reference/prototype order alternates per
input.

The median throughput fell from 29.67 to 29.52 tok/s, i.e. -0.69% on matched
deviations (−2.35 to +2.64%). Texts are identical and the peak RSS varies by less than 1
MiB. The filter estimates 4,534,272 groups in total and excludes none.

## Cache with Q8_0 keys and Q4_0 values

The GGUF remains the same. The prototype keeps the Q8_0 keys and decodes the Q4_0 value
blocks directly in the bundled SIMD accumulation. The prefill path dequantifies each
format independently. The reference uses Q8_0 for keys and values. The test at 16K
reproduces the document and the three revolutions of the decoding window, including the
prefix of 13,008 tokens.

| Turn | Q8_0/Q8_0, tok/s | Q8_0/Q4_0, tok/s | Change |
| --- | ---: | ---: | ---: |
| Measurement plan | 23.10 | 23.99 | +3.85 % |
| Reminder of the form | 22.56 | 24.10 | +6.83 % |
| Technical monitoring | 22.32 | 24.01 | +7.57 % |

The peak RSS fell from 1,397 to 1,362 MiB. Both formats find the exact inventory
code and threshold. Texts differ. The first token of the document comes in 65.38 s in
Q8_0/Q8_0 and 64.83 s in Q8_0/Q4_0. On the two follow-ups, the delay is increased from
1.53 to 1.95 s and from 1.21 to 1.54 s.

This format is discarded. In this document, the generation gain is of the same order as
that of the Q8_0 tile, which preserves the answers. The additional gain with the two
combined changes remains to be measured.

## Attention with long histories

Prototypes traverse the positions of the Q8_0 cache by 256 tiles before moving to the
next group of heads. This arrangement reuses the CPU cache lines while keeping the same
calculation order for each head. A variant also calculates once per query the entire
correction due to the change of key sign in VNNI.

The five executables restore the same state just before the last token of the prefill of
the document at 16K. The reference gives 22.77, 22.49 and 22.69 tok/s on the three
turns. The restoration is only used to control the placement of positions and avoid
recalculating the prefill for this comparison. The texts of the five variants are
identical and the RSS peaks differ by less than 1 MiB.

| Variant | Decoding deviations | Median |
| --- | --- | ---: |
| Position-based tile | +7.95 %, +2.13 %, +6.26 % | +6.26 % |
| Pre-calculated VNNI tile and correction | +7.55 %, +8.98 %, +6.96 % | +7.55 % |
| Group filling of dense causal mask | −2.59 %, +2.05 %, −1.06 % | −1.06 % |
| Direct detection of masked positions in FP16 | −2.42 %, +0.84 %, +0.53 % | +0.53 % |

Without tiles, the VNNI correction alone gives -2.77%, +1.11% and +1.25% on the
unrestored test. The grouped filling of the mask gives -0.26%, +0.58% and +2.37% in the
same test. These two isolated changes do not result in steady improvement.

The selected core processes no more than four groups of heads per pass and preserves the
calculation for configurations with more groups. The isolated test compares partial
bit-to-bit floating outputs over 96 combinations of sizes, slices and masks. They match.
The final core was replayed at 16K with the reverse order of passage.

| Turn | Reference, tok/s | Final kernel, tok/s | Change |
| --- | ---: | ---: | ---: |
| Measurement plan | 22.90 | 23.69 | +3.45 % |
| Reminder of the form | 22.65 | 24.82 | +9.58 % |
| Technical monitoring | 22.53 | 24.46 | +8.57 % |

The median paired difference is +8.57%. Responses are identical byte for byte and the
peak RSS varies by less than 0.1 MiB. Pre-calculated VNNI tile and correction are
integrated into the Q8_0 kernel.

## Selecting earlier passages

A second approach to reducing history preserves the most recent 6,144 positions and up
to six blocks of 256 old positions, selected by the words of the question by weighting
rare words. The selection applies only to layers of global attention in decoding. The
prefill and the size of the cache are identical to those of the reference.

On the 16K document, the median deviation is +9.03% for the direct question, with 22.15
to 22.75 tok/s in reference and 24.15 to 24.45 tok/s after selection. With a reworded
question and the order of the inverted variants, it is +7.55%, with 22.51 to 22.90 tok/s
in references and 24.21 to 24.40 tok/s after selecting. The prototype finds the code and
threshold in both cases, and its responses differ from those in the reference. The RSS
peak varies by less than 1 MiB. The selection is discarded. Its evaluation covers only
one document and the tile gets a comparable gain with access to all historical data.

## Profile-guided compilation

GCC collected a profile on an explanation of 80 tokens with four threads. The profile
covers x86 projections, their tiled cores, attention and sampling. The evaluation build
retains standard optimization for functions absent from the profile.

On six other conversation entries, to 4K and 192 tokens per response, the median is
increased from 29.17 to 29.38 tok/s. The median paired difference is +0.20% (−8.99 to
+4.83%). Texts are identical and the peak RSS varies by less than 1 MiB. The
profile-guided compilation is discarded.

The OGP at the prefill remains to be measured.

## Dequantizing keys and values during prefill

The Q8_0 kernel prepares each key, value and mask tile once for the four heads that
share the KV cache. Each head keeps its queries and softmax. The usual path processes
the other configurations. Two maintenance documents combine project reports with a sheet
to be found in the next turn. The contexts are worth 8,192 and 16,384 tokens, seeds
3026 and 3027 and the responses are capped at 96 tokens. The order of the three variants
is reversed between the documents. The prefill throughput measures the tokens submitted to
`commit` and the duration of this operation.

| Background | Tokens of the first turn | Reference prefill | Grouped prefill | Change | First token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K | 5,570 | 232.21 tok/s | 241.02 tok/s | +3.79 % | 24.00 → 23.12 s |
| 16K | 9,106 | 211.16 tok/s | 226.51 tok/s | +7.27 % | 43.14 → 40.22 s |

The three responses of each document are identical byte for byte, including with the
final kernel tested at 16K. Direct attention tests give the same bit-to-bit outputs with
partial tiles, with a causal mask, with a mask mixing finite values and excluded
positions, and without mask. The peak RSS increases by 0.96 and 1.08 MiB. The total
duration of the two conversations decreases by 3.14 and 5.31%. The kernel is integrated.
On a prompt of 1,056 tokens with the Q8_0 cache, two reverse-order comparisons give
medians of 277.56 and 279.88 tok/s respectively (+0.84%). The build of the application
and the Benchmark was verified with the built-in kernel.

## Tiling with an asymmetric cache

The two prefill conversations also compare Q8_0 keys and Q4_0 values with the already
integrated decoding tile. The reference quantizes the keys and values in Q8_0.

| Background | Decoding Q8_0/Q8_0 per turn, tok/s | Decoding Q8_0/Q4_0 per turn, tok/s | RSS gap |
| --- | --- | --- | ---: |
| 8K | 27.54 · 27.45 · 25.06 | 27.79 · 27.55 · 26.76 | −14.62 MiB |
| 16K | 26.05 · 25.77 · 25.95 | 25.98 · 26.03 · 26.17 | −24.46 MiB |

The median paired gain is +0.88% on the six rounds. The first prefill ranges from
+0.24% to 8K and from -3.22% to 16K. Of the three followed by less than 64 tokens, the
first token arrives about 43-46% later. The total duration increases by 0.36 and 3.03%.
The responses differ. At the limit of 96 tokens, the variant omits the verification date
found by the reference on the second document. The asymmetric cache is ruled out.

## Projection Q4_K VNNI/VBMI at the prefill

Three reports of 1,079, 2,975 and 3,115 tokens to 4K and 64 tokens generated compare the
current engine to the repacked path of llama.cpp, with and without the [upstream proposed VNNI/VBMI kernel](https://github.com/ggml-org/llama.cpp/pull/29397). Repacked
versions use the same F16 cache and GGUF.

| Prefill, tok/s | 1,079 tokens | 2,975 tons | 3,115 tons |
| --- | ---: | ---: | ---: |
| Current engine | 260.81 | 251.62 | 225.95 |
| Standard repacking | 177.15 | 171.78 | 169.63 |
| Repacking with VNNI/VBMI | 226.58 | 221.12 | 215.39 |

The kernel improves the standard repacking from 26.98 to 28.72 %. Compared to the
current engine, it loses from 4.67 to 13.13 % in prefill with about 674 MiB of RSS
extra. This path is ruled out.

A second prototype retains the GGUF weights in mmap and reorganizes only 16 weight lines
and up to 256 activations per worker to call the same kernel. Projections out of this
path and decoding use the reference engine. A second series alternates the order of
passage between the same documents.

| Size of prompt | Current engine | Temporary repacking | Change |
| ---: | ---: | ---: | ---: |
| 1,079 tokens | 251.36 tok/s | 224.81 tok/s | −10.56 % |
| 2,975 tons | 248.72 tok/s | 204.36 tok/s | −17.83 % |
| 3,115 tons | 246.38 tok/s | 199.86 tok/s | −18.88 % |

The peak RSS increases from 7.91 to 8.67 MiB. Temporary repacking is ruled out.

## 32K decode tiling validation

The benchmark uses a context of 32,768 tokens, seed 711 and four turns. Two sets of
reports are introduced on the first two rounds, bringing history to about 25,600 tokens.
The following turns require the code and threshold of the initial sheet, then
developments on the measuring plane. The generation is capped at 96 tokens per turn.

The two executables restore the same state before the last token of each of the two long
prefills. Each variant passes once in the first. The throughput of the table is about the
generation.

| Turn | Before tiled, two passages | With tile, two passages |
| --- | --- | --- |
| First turn of reports | 22.03 · 22.59 tok/s | 24.84 · 24.29 tok/s |
| Second report turn | 16.75 · 17.22 tok/s | 20.75 · 21.41 tok/s |
| Reminder of the form | 17.19 · 17.21 tok/s | 21.01 · 21.14 tok/s |
| Follow-up to the plan | 17.05 · 17.03 tok/s | 21.12 · 21.29 tok/s |

On the three long-historical turns, the median is 17.12 to 21.13 tok/s and the median
gain is +23.88 % (+22.22 to +25.01 %). The four outputs are identical byte for byte and
return the `AUBE-47-MICA` code and threshold of 68.4 °C. The peak RSS differs from 0.12
MiB at most. The result confirms the already integrated tile.
