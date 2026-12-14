# Q3 input groups, memory access and reasoning checks

Start with the integrated [scale search and prefetch](lfm3-q3-scale-search-2026-12-13.md).
Use [the usual prompts](lfm3-packed-weights-2026-12-13.md#conditions),
warm LFM3 1.7B Q4_K_M, i7-1195G7, native GCC Release, four workers
on CPUs 0–3, seed 412 and 32,768 positions of capacity. Short screens
use a 112-token limit unless stated otherwise. Times are seconds.
Use harmonic means for equal-length replies. No long-context speed
claim follows from the short screens.

## Selective reads

A graph timing probe on the French prompt suggested spending roughly
three fifths of execution time on feed-forward projections, including
SwiGLU. Repack the cached 7,680-input down projections by worker and
group of four inputs. Each group addresses 768 consecutive bytes across
512 outputs. Retain the same three bits, eight groups per scale, GFNI
extraction, VNNI products, activation quantization and bias. Sum each
group's four squared Q8_K values and skip below a fraction of mean group
energy in its 256-input block, rounding the threshold down. Exclude
skipped activations from the offset too. The zero control retains all
groups and reproduced the original French reply.

Score the [same two fixed continuations](lfm3-q3-decode-2026-12-12.md#quality)
in a separate full-logit mode. The unmodified cache reproduced the
previous 95 Linux and 154 C hits. Speed is one French reply per threshold,
in ascending order, without interleaved controls. Treat rates as screening
only. A single faster reply cannot demonstrate a gain.

| Threshold | tok/s | First token | Wall | Peak KiB | Hits / 512 | Perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | — | — | — | — | 249 | 14.82 |
| 0 | 38.46 | 1.92 | 5.00 | 1744772 | — | — |
| 0.1 | 37.86 | 1.99 | 5.10 | 1743480 | 248 | 15.34 |
| 0.25 | 40.82 | 1.92 | 4.83 | 1743284 | 249 | 16.00 |
| 0.5 | 41.70 | 1.93 | 4.78 | 1743276 | — | — |

At 0.25 the model called the phenomenon “vallée thermique” and
at 0.5 it produced “effet d'îlération”. Discard selective reads.

## Reasoning probe

Run a single five-item French prompt with greedy sampling in two fresh
processes. Pass the original and trial benchmark binaries to the script.

```sh
taskset -c 0-3 python3 tests/compare_logic.py --model "$MODEL" ./baseline ./build/LFM3ngine-bench
```

The script allows 224 tokens so that longer replies can finish.
The expected answers are 15, Tom, no, 10 and 35. Review the reply
against each key. The script returns 1 for a visible difference and
0 for identical text. It cannot certify reasoning. The reference got
the converse implication wrong. At 0.1 the same item failed. At 0.25
the model rejected the converse but put Léa last instead of Tom.
Both got four of five, with a new error hidden by the aggregate.
The restored benchmark matched the starting binary byte for byte
and returned identical text. Keep this probe separate from performance
measurements because the length and difficulty of replies vary.

## Exact layout screens

For each family run reference, the four variants in the order below,
the four in reverse, then reference. All French replies matched. The
first family targets L2 with T1 prefetch instead of T0. The second
interleaves contiguous runs of 1,664-byte Q3 blocks among workers,
keeping their row assignments and accumulation order intact.

| Family | Reference tok/s | Settings | Candidate tok/s |
| --- | ---: | --- | --- |
| T1 distance in tiles | 40.48 | 2, 6, 12, 20 | 40.45, 40.68, 40.70, 38.10 |
| Interleave in blocks | 40.53 | 1, 4, 8, 16 | 37.03, 37.44, 38.56, 40.16 |

A separate prototype enabled Q3 and the split vocabulary with two
workers on CPUs 0–1. French gave 36.56 and 37.38 tok/s and mean
first token 3.26 s. This also changes vocabulary partitioning.
Discard all three approaches.

Computing the first 16 signed scale costs in parallel across SIMD
lanes reproduced 20,000 synthetic blocks. The French 112-token
screen gave 42.54 → 41.60 tok/s and first token 2.07 → 1.92 s.
An alternative reduction initially read an uninitialized cost.
Exclude those two trials. After fixing the comparison, 20,000
synthetic blocks matched again and C gave 41.02 → 40.69 tok/s
and first token 1.895 → 1.865 s. Neither justified changing the
application. Scale fitting only runs on the first matrix visit.

## Shortening calibration

Search fewer magnitudes around the rounded maximum absolute weight
divided by four. Keep both signs, the importance weights, correction
and scale representation. The integrated version tests offsets −5
through +3. Six tests −3 through +2. Four tests −2 through +1.
Only preparation costs change directly. The resulting weight values
can change subsequent predictions.

Use [four fixed 256-token samples](lfm3-correction-2026-12-12.md#method)
with full logits, independently from decoding speed tests. The original
1,024-token scores come from that report. Rerunning the first 512
predictions reproduced the original hits and perplexity.

| Magnitudes | Hits / 512 | Perplexity | Hits / 1,024 | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| Nine | 249 | 14.82 | 503 | 14.84 |
| Six | 251 | 14.95 | 504 | 15.19 |
| Four | 247 | 15.18 | 487 | 15.34 |

Six answered the same four reasoning questions as the reference.
Four exceeded the 128-token cap on question five. At a 224-token
cap the same prompt finished in 140 tokens with five correct answers.
The additional texts show why this one prompt cannot establish overall
quality. On French, Six used “surfaces asphériques” for pavement.
Four gave a plausible explanation. Both C excerpts were incomplete
within the 144-token limit and used arrays as the list representation.

Run French in order 9, 6, 4, 4, 6, 9. On C, bracket a separate pair
of reference runs with each candidate. The long pair uses the
[GPL and follow-up prompts](lfm3-q3-scheduling-2026-12-13.md#validation)
in order 9, 4, 4, 9 with two 144-token turns per process. Report
average first-token times per turn and mean wall time per process.

| Workload | Magnitudes | tok/s | First token | Wall | Peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| French | 9 | 41.48 | 2.020 | 4.895 | 1744752 |
| French | 6 | 39.11 | 1.745 | 4.775 | 1743580 |
| French | 4 | 39.96 | 1.480 | 4.450 | 1743352 |
| C | 9 | 42.91 | 2.050 | 5.580 | 1742860 |
| C | 6 | 40.25 | 1.800 | 5.550 | 1742656 |
| C | 9 | 41.93 | 2.100 | 5.705 | 1742904 |
| C | 4 | 41.50 | 1.525 | 5.175 | 1743076 |
| GPL and follow-up | 9 | 38.21 | 22.175 / 0.290 | 30.165 | 1883388 |
| GPL and follow-up | 4 | 38.00 | 21.620 / 0.325 | 29.680 | 1883372 |

Both runs of each variant matched each other. Four changed the text on
all three workloads. Four cut mean time to first token by 26.7% on
French and 27.4% on C but showed no sustained throughput benefit.
The long pair lost 0.55% in decode, within run variability. Retain nine
magnitudes given the loss of 16 hits, higher perplexity and lack of
a consistent decode gain.

## Bandwidth and independent symbol compression

A separate hardware probe mapped the warm GGUF read-only, split whole
4 KiB pages into four contiguous ranges and XORed 64-byte vectors in
four independent accumulators per CPU on cores 0–3. Exclude the first
pass. The next five read 32.06, 33.01, 30.55, 33.47 and 32.91 GB/s.
These are sequential scan rates. Inference also performs arithmetic,
synchronizes and accesses noncontiguous rows.

Instrument the first French prompt to count individual three-bit
codes and signed scale bytes separately for each of the 103 matrices.
Compute the empirical Shannon entropy of each histogram, multiply by
its sample count and divide the sum by 1,328,545,792 weights.
Codes require 2.831 bits per weight and scales another 0.138 under
this model. Compared with 3.25 bits, ideal independent coding saves
8.66% of Q3 bytes. Even if only those reads took time and decoding
were free, the resulting throughput ratio would be 3.25 / 2.969,
about 1.095. This estimate does not bound approaches exploiting
correlations, different model representations or other hardware.
At 1.2 × 41.48 tok/s the unchanged Q3 tiles alone would account
for 26.9 GB/s of logical reads before vocabulary, other projections
and attention. The scan does not measure actual inference traffic.
