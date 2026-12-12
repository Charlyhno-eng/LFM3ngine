# Progressive reads for the two-bit vocabulary projection

## Experiment

The existing output projection scans 128,000 rows of eight 256-weight
blocks each. Each block contains 64 bytes of codes and a two-byte scale.
The scan therefore requests 67.584 MB of packed weights per token before
rescoring the shortlist with Q6_K. This experiment targets that scan,
without relying on previously emitted words or repeated sequences.

Split the packed weights into two contiguous arrays during initialization.
For each row, keep the first four or six blocks in the first array and the
remaining blocks in the second. Each worker fully evaluates its first 512
rows to seed the existing heap. Use the mean and population standard
deviation of these 512 partial scores to set a local threshold. For the
remaining rows, read the second array only when the partial score reaches
the mean plus half a standard deviation. Continue the four floating-point
accumulators in the original order, then use the existing heap and Q6_K
rescoring. End tokens retain their separate scoring pass.

This is a heuristic. A low partial score can be followed by a large
positive contribution. Even when every reference top-50 token survives,
a newly admitted Q6_K candidate can change the ranking. The first 512
rows per worker may also be unrepresentative for other languages.

## Conditions and screening

Use the [same prompts and machine as the layout trial](lfm3-cpu-layouts-2026-12-12.md#workloads)
at `9edbc31`. All runs used the warm LFM3 1.7B Q4_K_M GGUF, GCC 13.3
native Release, i7-1195G7 cores 0–3, four threads, Q8_0 cache, 32,000
positions, seed 412 and the default sampler. Each reply reached 144 tokens.
Short prompts started at 107 occupied positions, the handbook at 6,921
and its follow-up at 7,090.

A separate probe always completed the scan and recorded the normalized
partial scores of the 50 highest available reference logits before penalties.
The table counts entries below each threshold over 720 predictions. These
are screening counts, before any end-token recovery. Scores were logged
to four decimal places. The reference itself uses the two-bit shortlist.

| Initial blocks | Mean | Mean + 0.5 SD | Mean + 1 SD |
| --- | ---: | ---: | ---: |
| 4 | 3 | 32 | 243 |
| 6 | 0 | 0 | 7 |

At the selected threshold, the four-block filter flagged at least one
entry on 26 of 720 predictions. Neither filter flagged the highest logit.
The six-block result covers these 36,000 entries only.

## Standalone runs

The baseline brackets the two candidates in each workload. Four blocks
ran first on Linux and fiction, six first on C11 and the handbook. Each
cell gives the mean of two baseline runs followed by one run per candidate
in four-block then six-block order. Candidates logged a per-worker count
of completed rows to stderr. This adds a small measurement cost. Weight
sizes count logical bytes in the two-bit scan only, excluding cache-line
rounding, hardware prefetch and the unchanged Q6_K row budget.

| Workload | Decode (tok/s) | First token (s) | Wall (s) | Peak RSS (MiB) | Scan (MB/token) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linux | 30.70 / 30.35 / 31.18 | 0.455 / 0.460 / 0.460 | 5.30 / 5.37 / 5.23 | 1184.0 / 1184.1 / 1184.0 | 67.58 / 41.42 / 54.43 |
| C11 | 31.17 / 31.43 / 31.35 | 0.460 / 0.460 / 0.460 | 5.24 / 5.21 / 5.21 | 1183.9 / 1184.1 / 1184.2 | 67.58 / 40.86 / 54.11 |
| Fiction | 30.61 / 32.81 / 29.69 | 0.460 / 0.460 / 0.460 | 5.33 / 5.01 / 5.47 | 1184.0 / 1184.3 / 1184.1 | 67.58 / 41.58 / 54.57 |
| Handbook | 27.96 / 28.78 / 28.37 | 29.355 / 29.180 / 29.180 | 40.05 / 39.64 / 39.77 | 1343.2 / 1343.1 / 1343.0 | 67.58 / 41.20 / 54.24 |
| Follow-up | 28.33 / 28.84 / 28.55 | 0.330 / 0.330 / 0.330 | — | — | — |

The handbook process metrics cover both turns. The standalone rates
vary with host conditions. The alternating test below isolates smaller
changes by comparing nearby intervals within the same generation.

## Alternating runs

Use the [six-interval groups from the layout trial](lfm3-cpu-layouts-2026-12-12.md#within-reply-comparisons).
Each build retains both packed layouts for switching. A is the original
projection, B reads qualifying suffixes immediately, and C scans batches
of 64 rows, prefetching qualifying suffixes into L1 before completing them
in row order. The table shows median throughput changes over 23 groups
per turn. Projection timings include shortlist selection and rescoring
between worker barriers. Decode includes the rest of the model and sampling.

| Projection | Linux | C11 | Fiction | Handbook | Follow-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 immediate | +5.90% | +5.90% | +10.02% | +15.52% | +15.94% |
| 4 batched | +19.04% | +14.58% | +16.83% | +26.83% | +26.60% |
| 6 immediate | +1.56% | +7.88% | +1.99% | +4.71% | +6.87% |
| 6 batched | +4.04% | +7.55% | +6.29% | +7.80% | +13.48% |

| Decode | Linux | C11 | Fiction | Handbook | Follow-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 immediate | +3.08% | -0.02% | -1.19% | +2.11% | +2.26% |
| 4 batched | +2.14% | -0.10% | +3.12% | +0.31% | +2.17% |
| 6 immediate | +0.75% | +2.49% | -0.81% | +0.50% | +0.65% |
| 6 batched | +1.88% | +1.69% | +4.22% | +2.71% | +0.57% |

## Reversed order and additional languages

A second six-block run exchanged A and C in the rotation. The projection
gain was more consistent than the change in overall speed. For example,
the first Linux run saved about 64 µs at the median projection time,
compared with a roughly 32 ms decode interval. Other parts of decode
vary between tokens. The full percentage change cannot be attributed to
the projection alone.

| Six-block batch | Linux | C11 | Fiction | Handbook | Follow-up | French | Chinese |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Projection | +7.87% | +14.20% | +11.57% | +10.69% | +9.79% | +3.30% | +2.36% |
| Decode | +0.50% | +5.03% | +2.57% | +0.60% | +0.89% | −0.96% | +2.40% |

The two additional prompts were tested only in this rotation and in the
six-block probe before the final binary check.

- French, 113 positions. Explique en français comment fonctionne une pompe à chaleur et pourquoi son rendement varie en hiver.
- Chinese, 115 positions. 请用通俗的语言介绍城市里的树木如何影响夏季气温，并举几个具体例子。

On French prediction 126 the token ranked 49th before penalties had a
partial score 0.1722 standard deviations above its worker mean. The
filter would reject it. No other reference top-50 entry fell below the
cutoff in these two replies. The alternating runs produced identical
text to the probes. This is a limited check of sampled output. It does
not measure model accuracy across languages.

## Final binary check

One standalone pass ran the integrated six-block batch in the order
Linux, C11, fiction, French, Chinese, handbook and follow-up. The original
binary then ran the workloads in reverse order, keeping the two handbook
turns together. Each pair below lists the original result first. This
sequential check is sensitive to drift between processes.

| Workload | Decode (tok/s) | First token (s) | Wall (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Linux | 31.16 → 28.42 | 0.46 → 0.45 | 5.24 → 5.66 | 1184.0 → 1184.0 |
| C11 | 30.85 → 28.90 | 0.46 → 0.44 | 5.30 → 5.58 | 1183.9 → 1184.0 |
| Fiction | 31.14 → 29.54 | 0.46 → 0.44 | 5.25 → 5.47 | 1184.1 → 1183.8 |
| French | 30.85 → 30.15 | 0.51 → 0.50 | 5.34 → 5.42 | 1185.3 → 1185.4 |
| Chinese | 30.99 → 30.00 | 0.51 → 0.49 | 5.31 → 5.45 | 1186.1 → 1186.0 |
| Handbook | 28.70 → 28.76 | 29.08 → 29.33 | 39.59 → 39.86 | 1343.0 → 1343.0 |
| Follow-up | 28.61 → 28.52 | 0.33 → 0.33 | — | — |

All five short requests were slower in that pass. To check for drift,
repeat each short workload four times, switching binaries within each
workload. Linux, C11 and fiction used reference, candidate, candidate,
reference. French and Chinese used the opposite order. The table gives
two-run means.

| Workload | Decode (tok/s) | First token (s) | Wall (s) | Peak RSS (MiB) | Decode change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linux | 29.630 → 30.205 | 0.465 → 0.460 | 5.485 → 5.380 | 1183.979 → 1184.020 | +1.94% |
| C11 | 31.090 → 31.190 | 0.465 → 0.475 | 5.255 → 5.255 | 1184.055 → 1184.064 | +0.32% |
| Fiction | 30.625 → 30.345 | 0.460 → 0.460 | 5.325 → 5.370 | 1184.100 → 1184.039 | -0.91% |
| French | 30.590 → 30.230 | 0.510 → 0.510 | 5.380 → 5.430 | 1185.611 → 1185.525 | -1.18% |
| Chinese | 30.985 → 31.850 | 0.510 → 0.510 | 5.320 → 5.195 | 1186.023 → 1186.045 | +2.79% |

## Decision

Keep the six-block batched scan on the existing four-worker fast output
path. It reduced logical weight reads by about 19–20% in this projection
and improved projection throughput in every within-reply comparison.
Overall decode improved in 11 of the 12 six-block batched comparisons
across the two rotations. Standalone changes were mixed. There is no
established minimum gain for a conversation. Discard the four-block
variant because it excluded more reference candidates.

The layout is chosen when the packed weights are initialized. If a
grammar or a different worker count initializes them, the engine keeps
the original layout. Later grammar calls or changes away from four workers
always use all eight blocks even when the layout is split. Neither the
packed allocation size nor the deferred model load changed.

Every final transcript matched its reference byte for byte. Additional
24-token Linux comparisons at 1, 2, 3 and 4 threads and a four-thread
GBNF check with `root ::= "Hello" | "World"` matched too. The filter
can still change other replies.
