# Reusing Q8_0 scores after rejected attention pairs

The reference was the working tree after the [December 3 attention changes](lfm3-q8-last-push-comparison-2026-12-03.md). The prototype kept the four dot products for the second position if that position caused a pair to be rejected. It used those scores on the next iteration and recomputed the softmax with the updated state. The cache format, tile size and order of all contributions stayed the same.

The isolated comparison checked the attention partial maxima, sums and vectors across 960 cases with lengths from 4,064 to 5,197, different slice starts, absent and finite-bias masks, interior and trailing exclusions, three logit scales and four rounding modes. Every result matched bit for bit.

All model runs used LFM3 1.7B Q4_K_M under GCC 13 native Release on the Core i7-1195G7. Four threads ran on physical cores 0–3. The context budget was 32,000 tokens with Q8_0, the sampler used seed 412 for the controlled trials, and each reply could generate 192 tokens. The short prompts were a Linux memory-pressure explanation and a C11 ring buffer. The longer conversations asked for a performance acceptance plan and a follow-up based on two sets of project reports totaling about 26,500 and 47,800 characters.

The separate-process comparisons gave byte-identical short and medium-history replies. The elapsed time varied substantially with background activity, including in the short control below the wide-softmax dispatch threshold. The controlled benchmark used both kernels in each reply. A cycle measured four blocks of eight generated-token intervals in reference–candidate–candidate–reference order, with the opposite order in the next cycle. Each variant contributed 16 intervals per cycle. A separate set of eight intervals per reply counted the repeated score calculations in the reference. The throughput comparison excluded those intervals.

| Report history | Median paired decode change | Faster cycles | Repeated score calculations |
| --- | ---: | ---: | ---: |
| About 26,500 characters | −0.39% | 4/10 | 16,435 of 3,097,203 (0.53%) |
| About 47,800 characters | −0.87% | 4/10 | 18,267 of 5,494,043 (0.33%) |

The prototype was discarded. It added a conditional to each active position in the wide path to eliminate fewer than 0.6% of the score calculations. The controlled comparison favored the reference in 12 of 20 cycles.

## Short-chat CPU profile

A separate instrumented benchmark timed CPU graph nodes on the main worker through the existing end-of-node barrier. The SwiGLU fusion was assigned to its destination projection. The profile includes synchronization time. It covers 366 single-token passes over the two short prompts, after skipping the initial nine output tokens of each reply. A first run overlapped with heavy background activity and one reply fell to 7.28 tok/s. The repeat reached 28.64 and 27.90 tok/s. Both runs reproduced the reference replies byte for byte.

| CPU graph work | Repeat, ms/token |
| --- | ---: |
| Internal Q4_K projections | 25.25 |
| Internal Q6_K projections | 5.52 |
| Vocabulary projection | 2.83 |
| Attention | 0.35 |
| Other graph nodes | 1.03 |
| Total measured graph time | 34.98 |

Q4_K represents 72% of the measured short-chat graph time, consistent with the earlier profile of about 23 ms per token in Q4_K projections. The time includes the existing worker synchronization. [November 30 CPU profile](lfm3-throughput-campaign-2026-11-30.md#internal-projections-and-vocabulary)

The temporary benchmark binaries, instrumentation scripts and raw timings are in `/tmp/lfm3-reuse.t5Sj5d`.
