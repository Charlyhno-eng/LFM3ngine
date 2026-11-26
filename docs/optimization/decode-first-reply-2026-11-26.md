# First-reply decoding with Firefox running

The reference is the working tree at the beginning of the experiment. It
includes `ff96eba`, striped full-vocabulary verification, and the
[longest-suffix search](decode-2026-11-26-architectures.md). The i7-1195G7
ran native Release IK builds with GCC 13.3, OpenMP, and a 4,096-token
context. Firefox remained active under the user's normal workload.

Each run started a fresh process with the local Bonsai 2 2B PQ2_0 GGUF
and generated the first answer. Variants ran serially, reversing order
on alternate rounds. The elapsed time between the first and last token
gives decode throughput. Model loading and prompt processing are outside
that metric. First-token time starts after loading. Peak RSS, measured
with `/usr/bin/time`, includes model loading and backend buffers.
Pass the French prompts below with the corresponding seeds in the
confirmation table. For the Mars prompt and command, see the
[benchmark guide](benchmarking.md).

- « Explique en français, en détail, comment fonctionne le cache de pages
  sous Linux. Décris un exemple de lecture sur SSD et un exemple de
  pression mémoire. »
- « Un jardin partagé veut utiliser l’eau de pluie sans pompe électrique.
  Rédige en français un guide de conception détaillé, avec un exemple de
  dimensionnement, les contraintes du terrain et un plan de maintenance
  saisonnier. »

The initial three greedy 384-token Mars runs at the automatic worker
count reached 48.32 tok/s (46.91–50.06) and 0.40 s to the first token.
In a later 160-token screening round at four workers, the working tree
reached 49.67 tok/s (49.56–49.77). The archived build before the
longest-suffix change reached 48.58 (47.55–49.60), and the build before
striped full verification reached 48.46 (48.17–48.75). All responses
matched. The ranges overlapped.

## Screening

The tables give medians over two runs per variant unless stated
otherwise. Each variant is compared with the reference in its own round.
The four-worker runs generated the same text and token count.

| Trial | Prompt and reference tok/s | Variant tok/s |
| --- | --- | ---: |
| Compact five-trit packing for FFN down | Mars 160, 49.67 | 46.89 |
| Also pack the eligible attention projections | Mars 160, 49.67 | 47.60 |
| Extract sign masks with vector unpacks | Mars 160, 49.67 | 49.36 |
| Prepare lookup tables with VNNI word dot products | Mars 160, 49.67 | 49.31 |
| Busy-wait without PAUSE or yield after 32 spins | Mars 160, 49.67 | 48.83 / 49.53 |
| Prefetch eight lines ahead with T0, T1, or NTA | Mars 128, 49.47 | 49.14 / 49.30 / 45.22 |
| Prefetch sixteen or twenty-four lines ahead with T2, or omit prefetch | Mars 128, 49.47 | 48.79 / 50.20 / 47.56 |
| Unpin, pin to the second siblings, or allow both SMT siblings per worker | Mars 128, 49.47 | 49.02 / 48.59 / 46.60 |
| Quantize locally per worker with static or dynamic tiles | Mars 128, 49.47 | 45.49 / 45.95 |
| Share remaining R8 work in 64-, 128-, or 256-row tiles | Mars 128, 49.47 | 47.05 / 48.04 / 48.84 |
| Quantize during the signed Hadamard rotation | Mars 128, 49.47 | 49.34 |
| Prefetch twenty-four lines ahead | French page cache 160, 48.84 | 48.72 |
| Prefetch every other line at distances of eight, sixteen, and twenty-four | French page cache 160, 48.84 | 48.11 / 48.29 / 48.16 |
| Prepare the high two trits as a separate lookup | French page cache 160, 48.84 | 48.01 |
| Add or subtract lookup values directly in the accumulator | French page cache 160, 48.84 | 48.02 |
| Reuse lookups across pairs of internal tiles, with and without FFN down | French page cache 160, 48.84 | 43.41 / 46.39 |
| Permute looked-up bytes directly into contiguous rows | Mars 128, 48.97 | 49.37 |
| Pack scales in SIMD lane order, using scalar or vector sign masks | Mars 128, 48.97 | 49.97 / 49.80 |
| Align compact internal tensors to 64 bytes | Mars 128, 48.97 | 48.44 |
| Store codes before scales, with and without extra alignment | Mars 128, 48.97 | 46.42 / 46.44 |
| Place the positive five-trit codes in four aligned banks, with eight- or twenty-four-line prefetch | Mars 128, 48.97 | 49.63 / 48.29 |
| Cache the CPU graph plan by graph identity | French page cache 192, 48.92 / garden 256, 49.03 | 47.94 / 49.98 |
| Pack scales in lane order and store all logits in token order | French page cache 192, 48.92 / garden 256, 49.03 | 48.50 / 49.08 |
| Permute looked-up bytes into contiguous rows and prefetch twenty-four lines ahead | French page cache 192, 48.92 / garden 256, 49.03 | 48.75 / 49.97 |
| Keep partial output logits in SIMD lane order, with eight- or twenty-four-line prefetch | French page cache 192, 48.92 / garden 256, 49.03 | 49.60 / 48.03 on page cache, 50.05 / 50.10 on garden |
| Split lookup bytes by permutation, alone, with the lane-ordered kernel, or with four aligned lookup banks | French page cache 160, 45.82, three runs | 46.58 / 46.82 / 48.51 |
| Keep partial logits in lane order and extract sign masks with scalar BMI2 | French page cache 160, 45.82, three runs | 46.96 |

The thread sweep used 160 sampled tokens on the French page-cache prompt.
Two rounds gave 47.80 tok/s at the automatic four workers versus 42.06,
47.54, 46.06, 42.67, and 27.29 at two, three, five, six, and eight.
Worker counts can change the attention reduction order and generated text.
At four workers, the passive OpenMP wait policy and spin counts of 1,000
and 10,000 reached 48.02, 48.19, and 47.81 tok/s with identical output.
Keep four workers, the eight-line T2 prefetch, and the existing OpenMP
settings.

Throughput varied more in the last 160-token French round. The reference
ranged from 40.02 to 48.26 tok/s. The lane-ordered kernel reached 47.93
tok/s and the aligned lookup banks with byte permutations reached 48.51.
In a follow-up three-run Mars round at 192 tokens, the same builds reached
48.73 and 48.03 against 48.93 for the reference. Discard the lookup-bank
prototype after the crossover between prompts.

## Confirmation on first replies

Five alternating pairs compared the reference with the lane-ordered
AVX-512 kernel using the automatic worker count. The prototype packs the
FP16 scales in the order the SIMD unpack produces the integer sums. It
keeps floating-point accumulators in that order across all blocks and
across the output shortlist passes. It restores row order at the final
write. Vector unpacks also replace scalar bit extraction for the sign
masks. Each original FMA still takes place in the same order.

The table gives the median and range over five runs per build. The
paired change is the median of the five within-pair percentage changes.
All responses matched byte for byte, with the requested token counts.

| First reply | Tokens and sampling | Reference tok/s | Lane-ordered kernel tok/s | Median paired change | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| Science-fiction story set on Mars | 384, greedy | 49.89 (48.48–50.08) | 49.17 (47.61–50.14) | −0.18% | 1/5 |
| Linux page cache in French | 192, seed 2026 | 49.08 (47.62–49.90) | 49.19 (48.33–50.25) | +0.69% | 3/5 |
| Rainwater collection for a community garden in French | 256, seed 17 | 49.39 (48.58–50.79) | 50.14 (48.60–50.33) | +1.52% | 3/5 |

Median first-token latency was 0.39, 0.38, and 0.45 s on the reference.
The lane-ordered kernel gave 0.38, 0.38, and 0.44 s. Median peak RSS
stayed between 792.51 and 792.74 MiB across the six sets. The throughput
ranges overlapped on all three workloads. Discard this prototype because
its first-reply gains did not generalize across the three prompts.

## Grouping the internal projections

The last prototype packs internal projections by input block within
groups of output tiles. Each worker claims a group at a time and applies
one set of lookup tables to the group's tiles before moving to the next
input block. It uses the lane-ordered accumulators from the previous
prototype. The contiguous weight reads trade off against storing and
reloading the partial outputs between blocks.

Two alternating rounds generated 112 greedy Mars tokens. The reference
reached 48.75 tok/s (48.40–49.09) and the lane-ordered kernel reached
48.70 (47.95–49.45). Groups of four, eight, sixteen, and thirty-two
tiles reached 47.44, 46.09, 47.81, and 46.79 tok/s respectively. Every
run generated the same 112 tokens. Discard the grouped layout.

## Decode path and verification

The instrumented runs matched all 960 sampled logit checksums across the
reference and lane-ordered prototype. The Mars, Linux page-cache, and
rainwater replies opened one, one, and two prompt-lookup verification
windows respectively over 832 generated tokens. A 128-token repetition
control opened 23 windows. The three first-reply workloads mostly use
single-token decode under the application defaults.

For a direct single-token test, temporary builds disabled prompt lookup
in both engines. In three alternating pairs on the 192-token page-cache
reply, the reference reached 48.45 tok/s (47.20–49.73) and the
lane-ordered kernel reached 48.31 (47.48–49.50). It won one pair and
the median paired change was −0.29%. Median first-token latency was
0.38 versus 0.39 s. Median peak RSS was 765.71 versus 765.53 MiB.
All six responses matched the original sampled reply.

The engine source was restored to the experiment's reference.
The rebuild produced identical benchmark, engine module, X11 launcher,
and GTK executable files. A smoke test loaded the rebuilt module using
the GTK app's loader. It stopped streaming after 32 tokens, answered a
follow-up in the same context, and answered a new question after a
reset. Its outputs and status codes matched those of the original module.
