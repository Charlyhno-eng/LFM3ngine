# PQ2 weight prefetch in single-token decode

The reference is the same working tree used for the
[first-reply experiments](decode-first-reply-2026-11-26.md). Use the native
Release IK build, GCC 13.3, OpenMP, Bonsai 2 2B PQ2_0, four physical-core
workers, and a 4,096-token context on the i7-1195G7. Firefox remained open.
The reference reached a median of 60.55 tok/s over three preliminary
192-token greedy Mars runs (59.38–60.86 tok/s, 0.34 s to the first token).
The foreground benchmark saw different background load later in the
session, so each comparison uses its own alternating before-and-after runs.

Each generation is the first reply in a fresh process. Decode throughput
covers the interval between the first and last generated tokens.
First-token latency starts after the model loads. See the
[benchmark guide](benchmarking.md) for the command and Mars prompt and the
[first-reply record](decode-first-reply-2026-11-26.md) for the French prompts.

## Screening

The R8 16-row AVX-512 kernel consumes two streams of packed PQ2 weights.
The trial prefetches each stream on single-row calls. It crosses into the
next tile when the current worker has another complete 16-row tile in its
range. It preserves the packed weights and the order of accumulation.
Tests varied the prefetch hint and distance.

The synchronization prototypes use one cache line per worker. The gather
barrier has worker zero observe all three peer arrivals and publish the
release. The tree first pairs workers 0/1 and 2/3, then releases all workers
from worker zero. The convolution prototypes use the existing batched
SIMD implementation for one token or a dedicated AVX-512 transpose.

| Workload | Runs per build | Trial | Reference tok/s | Trial tok/s |
| --- | ---: | --- | ---: | ---: |
| Mars, 128 tokens | 3 | Gather or tree barrier | 49.77 | 48.76 / 50.12 |
| French page cache, 112 tokens | 2 | R8 with T1 one block ahead | 66.37 | 67.43 |
| French page cache, 112 tokens | 2 | R8 with T2 two blocks ahead | 66.37 | 67.75 |
| French page cache, 112 tokens | 2 | R8 with T2 four blocks ahead | 66.37 | 68.19 |
| French page cache, 112 tokens | 2 | R8 with NTA two blocks ahead | 66.37 | 62.59 |
| Mars, 128 tokens | 3 | R8 with T2 four blocks ahead | 66.91 | 68.04 |
| Mars, 128 tokens | 3 | AVX-512 or AVX2 one-token convolution | 66.91 | 65.96 / 67.58 |
| French page cache, 112 tokens | 2 | R8 with T2 four blocks ahead, under higher load | 49.00 | 49.08 |
| French page cache, 112 tokens | 2 | Compute both future addresses outside the four-group loop, T2 three, four, or six blocks ahead | 49.00 | 49.31 / 48.35 / 48.70 |

The responses and token counts matched in every screening run. The
gather barrier and the NTA hint reduced throughput. The tree barrier and
AVX2 convolution differences overlapped the reference and were smaller
than the R8 prefetch difference in the corresponding screen.
The future-address variants overlapped the original four-block prototype.

## First replies under the application defaults

These five alternating pairs per prompt compare the reference and the
initial T2 four-block trial. Each range covers five runs and the percentage
is the median of the within-pair changes. All 30 responses matched their
respective reference text and token counts.

| First reply | Tokens | Reference tok/s | R8 prefetch tok/s | Median paired change | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mars story, greedy | 384 | 66.99 (60.85–67.73) | 67.28 (50.91–68.90) | +0.53% | 4/5 |
| French page cache, seed 2026 | 192 | 48.99 (47.88–49.66) | 49.43 (48.27–49.96) | +1.50% | 3/5 |
| French rainwater guide, seed 17 | 256 | 49.48 (48.56–50.96) | 49.09 (48.90–49.28) | −0.81% | 1/5 |

Median first-token latencies were 0.32 to 0.32 s, 0.38 to 0.39 s, and
0.45 to 0.45 s respectively. Median peak RSS differences were below
0.2 MiB in all three comparisons. Background load increased during the
Mars measurements, most visibly in the fifth pair.

## Single-token decode with prompt lookup disabled

Two temporary builds prevent either engine from opening a prompt-lookup
window. Five alternating pairs on the 192-token French page-cache prompt
with seed 2026 gave a reference median of 48.50 tok/s (48.37–49.00) and
a prototype median of 49.14 tok/s (47.48–49.85). The median paired gain
was 1.59%, with the prototype faster in three pairs. Median first-token
latency was 0.38 s for both and peak RSS was 765.49 to 765.55 MiB.
All ten responses matched the results with the application's defaults.

## Integrated Release build

The normal CMake build applies the four-block T2 prefetch to the
single-row AVX-512 PQ2 R8 code. It generates a patched build copy of
the pinned backend source. The benchmark and GTK engine module both
link the patched backend. Four alternating pairs per prompt used the
application defaults, including automatic worker selection.

| First reply | Tokens | Reference tok/s | Integrated tok/s | Median paired change | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mars story, greedy | 384 | 48.38 (47.65–49.74) | 48.88 (47.35–50.73) | +1.87% | 3/4 |
| French page cache, seed 2026 | 192 | 49.20 (49.13–49.60) | 48.94 (48.05–49.51) | −0.41% | 2/4 |
| French rainwater guide, seed 17 | 256 | 49.33 (48.31–50.13) | 50.00 (49.10–51.33) | +2.54% | 3/4 |

All 24 responses matched. Median first-token latencies were 0.39 to 0.38 s,
0.39 to 0.39 s, and 0.46 to 0.45 s. Median peak RSS changed by at most
0.12 MiB. The French page-cache and rainwater prompts changed direction
between the prototype and integrated comparisons.

Five more pairs per prompt used the integrated backend with prompt lookup
disabled in both engines. The two French prompts retained their seeds and
token counts. Responses matched within all 10 pairs.

| First reply with prompt lookup disabled | Tokens | Reference tok/s | Integrated tok/s | Median paired change | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| French page cache, seed 2026 | 192 | 49.31 (48.81–51.43) | 50.86 (49.39–51.43) | +4.20% | 3/5 |
| French rainwater guide, seed 17 | 256 | 49.75 (48.13–51.05) | 49.80 (48.74–51.31) | +2.07% | 4/5 |

Median first-token latency was 0.38 s for the page-cache prompt and
0.45 s for the rainwater guide with either build. Median peak RSS
differed by at most 0.07 MiB.

Keep the four-block T2 prefetch. It improved seven of the ten integrated
single-token pairs and eight of the twelve pairs with the application
defaults. The size and direction of individual changes varied with
workload and background activity. The other prototypes were discarded
after screening.

Instrumentation confirmed 960 matching sampled logit checksums across
the three first replies and a 128-token repetition control. The four
workloads opened one, one, two, and 23 verification windows respectively
in each build. Bonsai 2 4B PQ2_0 and Qwen 3.5 0.8B Q4_K_M each generated
the same 64-token greedy story as their reference in one compatibility pair
per model (19.05 to 19.69 and 48.52 to 46.76 tok/s respectively).
The rebuilt GTK engine
module also matched the reference when stopped after 32 tokens, asked
a follow-up in the same context, and asked a fresh question after a reset.
The X11 launcher and GTK executable matched their original SHA-256 hashes.
