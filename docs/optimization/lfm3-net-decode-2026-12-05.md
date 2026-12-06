# Decode throughput on natural short and long conversations

The reference was the working tree at the start of the experiment, including the
local Q8_0 attention changes. The model was LFM3 1.7B Q4_K_M throughout. Tests
used GCC 13.3 native Release, llama.cpp b11960 and four threads on physical
cores 0–3 of the Core i7-1195G7. The laptop was on AC power with the desktop
running. The GGUF was warm in the page cache. The normal chat sampler used seed
412 and a 32,000-token budget. Decode rates exclude the time to the first token.

The short prompts asked about Linux memory reclaim, a C11 ring buffer, and the
opening scene of a story. The long conversation supplied 23,174 characters
from the November 28 project reports and asked for an acceptance plan. The
follow-up asked for a handbook section incorporating the inventory code,
temperature threshold and audit date given at the start. In the first runs
with a 128-token cap, the Linux question reached 27.25 tok/s and the two long
turns reached 24.38 and 24.07 tok/s. The long reference repeated at 20.36 and
20.50 tok/s. The first-token delay varied from 27.10 to 33.95 seconds on the
initial long turn.

## Comparisons inside a reply

The temporary benchmark binaries selected either kernel for each block of eight
generated-token intervals. Each measurement cycle used reference, candidate,
candidate, reference or the reverse. The initial prompt processing used the
reference. Each reported result is the median change over five cycles of 32
intervals with a 161-token reply cap. The candidate and reference rates within
a cycle use the same number of intervals. The ring-buffer prompt used the
opposite starting order to the Linux prompt.

| Projection experiment | Linux memory | C11 ring buffer | Decision |
| --- | ---: | ---: | --- |
| L2 prefetch of every weight cache line two rows ahead | −2.20% | +6.75% | Discarded |
| SIMD block loop without explicit unrolling | +0.57% | −2.74% | Discarded |
| Byte VNNI dot product followed by scale multiplication | −2.65% | −2.27% | Discarded |
| 256-bit VNNI for low and high Q4_K nibbles | −4.08% | −1.05% | Discarded |

| Q8_0 attention experiment | Long first turn | Long follow-up | Decision |
| --- | ---: | ---: | --- |
| Reduce four attention scores in one 512-bit vector | +2.98% | −2.28% | Discarded |
| Keep value accumulators in registers for four positions | +0.41% | +0.54% | Discarded |
| Keep value accumulators in registers for eight positions | +1.76% | −1.13% | Discarded |
| Keep value accumulators in registers for sixteen positions | −0.04% | +0.08% | Discarded |
| Share query registers while scoring two cache positions | +0.85% | −0.92% | Discarded |

The value accumulator trials used blocks whose positions left the running
softmax maximum fixed. Positions that could raise a maximum took the existing
path. Each accumulator used the same sequence of fused multiply-add operations.
The five trials produced byte-identical transcripts on the long conversation.

On a second history containing 15,674 characters of reports, sharing the
query registers measured −3.13% in the first turn and +8.01% in the follow-up.
The alternating run started with the candidate. A separate reference reached
24.30 and 24.49 tok/s and produced the same two answers byte for byte.

On the 55,000-character history, the same variant measured +5.10% in the
first turn and +1.07% in the follow-up. Across the ten cycles the median change
was +1.14%. The mixed-kernel run returned 21.65 and 21.73 tok/s overall. The
follow-up recalled archive ET-551 and its review date. The gains across the
three histories were inconsistent, so the variant was discarded.

Specializing the row loops for widths of 2,048 and 7,680 also lost throughput.
Unrolling by four gave −2.66% on the Linux question and −5.31% on the story.
Unrolling by eight gave −0.99% and −2.03% respectively. The story ended at
157 tokens and contributed four complete cycles per variant.

## Separate-process screening

The ring-buffer question used a 128-token cap. The reference runs bracketing
the screen measured 25.04 and 25.42 tok/s.

| Variant | Decode, tok/s |
| --- | ---: |
| llama.cpp CPU weight repacking | 23.04 |
| Clang 18 for the projection and Q8_0 decode attention source files | 26.10 |
| GCC with preferred 512-bit vectors on those source files | 24.16 |
| GCC without the second instruction scheduling pass on those source files | 25.97 |
| Contiguous first three quarters of each projection | 25.26 |
| Fully contiguous projection | 25.02 |
| Shared projection queue for all rows | 25.94 |

Repacking changed the reply and increased peak RSS from approximately
1,200 to 1,874 MiB. The remaining screened variants reproduced the reference
reply byte for byte. Their individual screening rates did not establish a
gain across workloads. The initial prefetch screens also tested L1 and
non-temporal hints. Their 100-token Linux rates were 25.34 and 18.88 tok/s
against bracketing reference rates of 23.76 and 27.19 tok/s.

On the long history, the prototype that used the head-parallel split
whenever the Q8_0 cache tensor had at most 1,024 positions reached 23.39 and
23.92 tok/s. The transcript matched the 128-token reference. The shorter
F16 control used a 4,096-token budget and scheduler placement across all
eight logical CPUs. The Linux answer reached 24.75 tok/s with four workers.

## Memory bandwidth

A separate read-only scanner consumed the warm GGUF in contiguous ranges, using
512-bit loads and four independent accumulators per worker. With one warm-up pass
and 15 timed passes, four workers averaged 26.72 GB/s. Eight workers with SMT
averaged 24.28 GB/s. The earlier tensor inventory estimates about 0.95 GB of
weight reads per decoded token. At 27.25 tok/s this is about 25.9 GB/s of weight
traffic alone. The comparison gives the scale of the available bandwidth in
this session. The scanner measures sequential file reads.
[Tensor inventory](lfm3-throughput-campaign-2026-11-30.md#internal-projections-and-vocabulary)

No prototype established a substantial decode gain across short and long
conversations, and all production candidates were discarded.

## Terminal check

The normal terminal executable and benchmark built successfully. With no
arguments, the terminal welcome screen used about 2.9 MiB RSS in a pseudo
terminal and had no inference module mapping before the first prompt. A prompt
loaded the model, generated a reply and exited cleanly with `/quit`. Redirected
input also verified recall of the inventory code across two turns and a fresh
reply after `/new`.

## Reproduction

```sh
cmake --build build --target LFM3ngine-bench -j 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
taskset -c 0-3 ./build/LFM3ngine-bench --model "$model" --threads 4 \
  --context 32000 --max-tokens 128 --seed 412 \
  --prompt 'Explain how Linux reclaims memory under pressure. Use a concrete example involving anonymous and file-backed pages.'
```

The temporary sources, binaries and raw measurements are in
`/tmp/lfm3-net.mAjykB`.
