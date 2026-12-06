# Q8_0 decode attention tile size

The reference is the local tree at `f88971b` with paired softmax and paired
value accumulation. The experiment keeps the same model weights and Q8_0 cache
layout. It changes how the four K/V groups visit the cache. With four groups,
32 positions touch about 34 KiB of key and value data compared with about
272 KiB at 256 positions. A smaller tile can reuse more of those cache lines in
the 48 KiB L1 data cache of the Core i7-1195G7.

The only model was LFM3 1.7B Q4_K_M. The warm GGUF ran under llama.cpp b11960
and GCC 13.3 native Release, on four physical cores (CPUs 0–3), with the
default chat sampler and a 32,000-token Q8_0 context budget. Decode throughput
excludes the interval up to the first token. There was one inference process
at a time.

## Screening

One temporary benchmark selected an attention kernel every eight generated
token intervals within the same conversation. Each 14-window cycle included
two windows per kernel in mirrored order. The order rotated in the next cycle.
The table reports the median of six paired changes per conversation. Each
turn generated 225 tokens and covered a plan based on engineering reports or
one of two follow-ups. The opening questions had 7,293 and 15,855 tokens
before chat framing.

| Kernel variant | 7,293-token opening | 15,855-token opening |
| --- | ---: | ---: |
| Vector reduction of four query-head scores | +1.06% | +1.15% |
| 32-position K/V tiles | +1.15% | +2.37% |
| 64-position K/V tiles | −0.75% | +0.10% |
| 1,024-position K/V tiles | +0.76% | −4.45% |
| Double-precision exponential with the scale encoded in the exponent bits | +0.49% | +1.18% |
| Incremental pointers for K/V rows | +0.36% | −0.21% |

The windowed measurements had a wide spread. With two separate binaries and
144 tokens per turn on the 15,855-token prompt, the score reduction gave
23.24 → 23.53, 23.97 → 23.64 and 24.25 → 24.15 tok/s. All three
answers matched byte for byte. The 32-position variant had the best screening
median on both histories and advanced to separate-process validation.

## Separate-process validation

The production candidate uses 32 positions in the existing wide-softmax
branch, starting at 4,096 cached positions with glibc, AVX-512VL, FMA and
round-to-nearest. The scalar branch uses 256 positions. It retains the full
history and the order of the floating-point contributions to each head.
The direct comparison matched partial maxima, sums and accumulation vectors
bit for bit across 3,168 cases with varying lengths, heads, masks, slice
starts, logit scales and rounding modes. The source also compiled for
Haswell and Ice Lake without AVX-512VL.

| Conversation | Turn | Reference → 32 positions (tok/s) | Change |
| --- | --- | ---: | ---: |
| 7,293-token opening, fresh | Validation plan | 26.27 → 26.62 | +1.33% |
| | Diagnosing throughput | 26.30 → 26.76 | +1.75% |
| | Operator report | 25.26 → 26.76 | +5.94% |
| 13,339-token opening, restored, reference first | Acceptance protocol | 24.22 → 24.92 | +2.89% |
| | Tunnel incident report | 24.30 → 24.65 | +1.44% |
| | Rollback criteria | 24.66 → 24.63 | −0.12% |
| Same restored opening, candidate first | Acceptance protocol | 24.50 → 24.91 | +1.67% |
| | Tunnel incident report | 24.69 → 24.95 | +1.05% |
| | Rollback criteria | 24.62 → 25.02 | +1.62% |

The 7,293-token conversation used a cap of 144 tokens per turn and seed 922.
The restored conversation used 192 tokens and seed 7012. Checkpointing saved
the K/V and recurrent state before the last prompt batch. Both binaries
replayed from that checkpoint and ran the remaining batches and turns in
the engine. The checkpoint changed the wording relative to the fresh
session. Within each reference/candidate pair the replies matched byte for
byte. Each recalled `NORD-82-LIN` and 53.7 °C.

A fresh run of the 13,339-token case gave 24.15 → 25.05, 24.49 → 12.89 and
24.16 → 15.85 tok/s with identical output. Desktop load increased during
the candidate's last two turns. The retained estimate uses the repeated
checkpoint comparisons and the separate 7,293-token conversation.

A short C11 ring buffer conversation used seed 822 and 224 tokens per turn.
It gave 29.05 → 29.37, 28.09 → 29.28 and 28.92 → 28.82 tok/s with identical
replies. These turns use the 256-position branch and serve as a variability
control. Peak RSS changes in the timed validation runs
ranged from −368 to +344 KiB.

The 32-position tile was kept. The median paired gain over the nine
long-history turns was **+1.62%**, with eight faster turns. The medians
were +1.75% on the fresh 7,293-token opening and +1.53% across the two
orders of the restored 13,339-token opening. The restored conversation
took 27.08 → 26.70 seconds and 26.86 → 26.54 seconds. The fresh
7,293-token conversation took 51.04 → 51.72 seconds, including prefill
and startup.

Both application targets were rebuilt. The benchmark's machine code matches
the timed candidate. With redirected input, the terminal reported 2.2 MiB RSS
before opening the model, used the Q8_0 cache and recalled a code on the
second turn.

## Large pages for the dense K/V cache

The prototype asked Linux for transparent huge pages in the aligned part of
the CPU K/V buffer at cache capacity of at least 8,192 positions. It used the
256-position reference tile and the 13,339-token checkpoint. The three
turns gave 24.69 → 24.01, 24.10 → 25.02 and 24.11 → 23.91 tok/s, a paired
median of −0.83%. Outputs matched byte for byte. The candidate mapped up
to 198 MiB of anonymous huge pages during generation. Peak RSS increased
from 1,388,740 to 1,432,036 KiB (+42.3 MiB). The candidate was discarded.

The benchmark runner, prototypes, temporary checkpoint and raw timings are
in `/tmp/lfm3-follow.CNAMVG`.
