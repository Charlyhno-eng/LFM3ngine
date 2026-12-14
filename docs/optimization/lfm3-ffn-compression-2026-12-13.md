# Compressing feed-forward projections during decode

Compare against the corrected 32-weight cache at 5ca073e. Use the
[same hardware, benchmark, prompts and sampler](lfm3-packed-weights-2026-12-13.md#conditions)
with a 128-token cap. Run one fresh process at a time in baseline,
candidate, candidate, baseline order per prompt. Pool decode intervals
by dividing their count by their total duration reconstructed from
printed rates. TTFT and wall time are means in seconds. RSS is peak
KiB. All conversions are transient. Prompt batches use the GGUF.

## Skipping small SwiGLU outputs

Record dequantized Q8_K input to the 23 cached down projections for
95 decode steps of the French prompt. Rank activations within each
projection and token by squared magnitude. Averaging the fraction of
energy in the smallest 40% over every third vector gives 0.64% for
individual channels, 5.72% for groups of four and 16.97% for groups of
32. Ranking channels once on the first 16 steps and dropping the bottom
40% would discard 19.52% of subsequent energy on average across layers.
Energy is a proxy that ignores the projected direction and weight norm.

For a dynamic test, keep channels above 0.6 times the current mean
absolute activation. On every ninth recorded vector this would skip
49.7% and discard 1.40% of energy on average. Repack the down matrices
by column for contiguous reads of selected channels. Fit signed four-bit
weights across 64 outputs, with a least-squares scale after rounding
relative to the signed extremum divided by −8. Accumulate in FP32 with
a 1.01 gain and no mean correction on these matrices. Split each
worker's 512 outputs into two 256-output passes to limit register use.
Other matrices retain their usual precision. Four-bit storage plus
scales costs an extra 53.91 MiB before allocator effects.

On the [fixed Linux and C samples](lfm3-correction-2026-12-12.md#method)
the one-pass implementation scored 247/512 and 15.04 perplexity versus
249 and 14.82. Raising the threshold to 0.9 gave 242 and 15.00.
Timing below uses two passes with the same per-output arithmetic at
0.6. The test changes quantization and execution together, so it
cannot isolate the quality cost of skipping channels.

| Prompt | Base tok/s | Sparse tok/s | Change | TTFT | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| French | 38.10 | 35.01 | −8.09% | 2.37 / 2.64 | 5.92 / 6.49 | 1,744,004 / 1,797,708 |
| C | 40.64 | 33.99 | −16.36% | 2.46 / 2.64 | 5.82 / 6.60 | 1,741,636 / 1,796,388 |
| GPL | 36.10 | 32.19 | −10.83% | 22.92 / 22.63 | 26.66 / 26.81 | 1,882,220 / 1,937,488 |
| Pooled | 38.19 | 33.69 | −11.78% | | | |

Discard. Skipping columns saved logical reads but also gave up dense
VNNI dot products. The combined change regressed on every prompt.

## Two bits per weight with finer scales

Change one projection family at a time in layers 1 through 23. Use
−3, −1, 1 and 3 with one eight-bit scale per 16 consecutive weights.
Search ten magnitudes around max absolute value divided by three,
using the existing prompt energy weights, mean correction and 1.02
output multiplier. A tile holds 64 bytes of codes and 16 bytes of
scales for 16 rows by 16 inputs. Use GFNI to unpack codes directly
into 0, 2, 4 and 6 and subtract three times the activation sum.
That reduces each affected family from 140.16 to 107.81 MiB.

| Two-bit matrices | Gain on their output | Linux hits | C hits | Combined hits / 512 | Perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | — | 95 | 154 | 249 | 14.82 |
| Up | 1.02 | 82 | 145 | 227 | 19.53 |
| Down | 1.02 | 86 | 139 | 225 | 19.85 |
| Gate | 1.02 | 92 | 154 | 246 | 17.78 |
| Gate, layers 12–23 | 1.06 | 91 | 154 | 245 | 15.76 |
| All three, layers 20–23 | 1.06 | 88 | 146 | 234 | 16.49 |

The last two screens also changed the output gain to test stronger
compensation for shrinkage. They each save only 16.875 MiB in tiles.
Even the best perplexity in the screen is 6.3% higher than baseline.
Hits are counts on the same texts, with no requirement for correct
positions to coincide. These small development samples measure
next-token prediction, with no direct measure of factual accuracy.

Time Gate across layers 1–23 because it has the strongest quality
results among the three equal-size reductions. Use standalone binaries
with a temporary runtime matrix selector in the experimental build.

| Prompt | Base tok/s | Gate tok/s | Change | TTFT | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| French | 39.64 | 42.05 | +6.09% | 2.39 / 2.44 | 5.81 / 5.67 | 1,744,160 / 1,709,216 |
| C | 39.93 | 41.41 | +3.70% | 2.43 / 2.44 | 5.83 / 5.72 | 1,741,412 / 1,708,468 |
| GPL | 37.95 | 38.33 | +1.02% | 22.41 / 22.39 | 25.99 / 25.91 | 1,882,280 / 1,849,308 |
| Pooled | 39.15 | 40.53 | +3.53% | | | |

Each configuration contributed 762 decode intervals. Long-context
rates in run order were 38.82, 38.17, 38.50 and 37.11 tok/s. The
spread between baseline runs exceeds the measured advantage. In the
C example the baseline started implementing the function, while Gate
gave only its prototype and a discussion of ownership within the cap.
Both answered with arrays. Neither sample establishes correctness.

## Decision

On the four 256-token continuations, Gate with the timed 1.02 gain
scored 92, 154, 123 and 114 hits (Linux, C, architecture, GPL).
The corrected baseline scored 95, 154, 128 and 126. Combined hits
fell from 503 to 483 out of 1,024 and perplexity rose from 14.84
to 17.24 (+16.2%). Raising the Gate gain to 1.06 over layers 1–23
gave 240/512 and 17.75 perplexity on Linux and C, close in perplexity
to the 1.02 version with six fewer hits.

Keep the corrected three-bit cache. The gate-only approach saves
32.34 MiB of tiles but gives up too much prediction quality for the
observed speed change. No tested change delivers 20% across prompts.
The rebuilt benchmark matched the original binary byte for byte.
