# Shared SIMD work in CPU projections and attention

Kinetic reuses quantized operands across multiple dot products. An
ik_llama.cpp change similarly reuses broadcasts in its quantized
matrix–vector kernels. These experiments apply the same idea to Mini
Inference's existing CPU backend while continuing to map the original
GGUF directly. [Kinetic 0.1.1](https://github.com/veloresearch/kinetic/releases/tag/v0.1.1) · [ik_llama.cpp PR 2813](https://github.com/ikawrakow/ik_llama.cpp/pull/2813)

## Benchmark conditions

LFM3 1.7B Q4_K_M ran on an Intel Core i7-1195G7 under Linux, using
llama.cpp b11960 from Mini Inference commit `1538b48`. The reference
and experimental `mini-inference-bench` binaries were built in Release
with GCC 13.3 and native CPU instructions. Each run used four threads,
seed 2026, the default sampler, warm model pages and two successive
prompts with the conversation context reused. The experiments ran
serially. Confirmation runs alternated the order of the two builds.
Throughput is total generated tokens divided by the combined decode
time of the two replies. First-token times come from the benchmark.
Peak RSS comes from GNU `time`. SHA-256 comparisons cover the full
generated output of each conversation.

## Projections and prompt processing

The first prototypes shared the Q8_K activation pair sums across Q4_K
output rows and used AVX-512 VBMI to unpack Q4_K scales and offsets.
Initial screening used two natural conversations, a story and an
explanation of Linux page eviction, with 96 tokens per reply and a
4,096-token context. Both replies in each pair were identical. The
individual changes and their combination were dropped.

| Change | Story, tok/s | Linux, tok/s |
| --- | ---: | ---: |
| Reference | 26.14 | 26.92 |
| Shared Q8_K pair sums | 25.88 | 26.17 |
| AVX-512 VBMI unpacking | 26.16 | 26.25 |
| Shared sums and VBMI unpacking | 26.19 | 27.02 |

A second set of prototypes tested two independent VNNI integer
accumulators and 64-byte-aligned activation bytes. Two accumulators
gave 25.95 versus 26.18 tok/s on the story. Alignment copies up to
8 KiB of activation bytes per worker and reuses the copy across
Q4_K and Q6_K output rows. A first story trial rose from 25.93 to
27.07 tok/s. The follow-up used three alternating pairs each for the
story, Linux explanation and SQLite queue, with 96 tokens per reply.
Median throughput across all nine pairs was 27.13 tok/s with the
reference and 27.12 with the aligned activations. Peak RSS was
1,120 MiB in both builds. All nine pairs produced identical output.

| Conversation | Reference, tok/s | Aligned, tok/s | Paired changes |
| --- | ---: | ---: | ---: |
| Story | 27.21 | 27.01 | −1.71% to −0.28% |
| Linux page eviction | 27.10 | 27.12 | +0.11% to +0.50% |
| SQLite queue | 27.18 | 27.12 | −0.35% to +0.22% |

Two additional pairs used the onboarding conversation with an
8,192-token context. Alignment gave 26.41 versus 26.28 tok/s, with
individual changes of −0.85% and +1.76%. The two accumulator and
alignment variants were dropped.

The prompt-processing variants reduced the output tile from 256 to 128
or 64 rows and cleared only the active section of the accumulation
buffer. On an onboarding prompt using the architecture and Linux
guides at a 4,096-token context, with two 64-token replies, time to first
token rose from 8.43 s to 8.79 s and 9.40 s. The generated text was
identical. A control run with tiling disabled altogether took 26.48 s
to the first token versus 8.36 s with default tiling. Forcing the tiled
matrix–matrix path during decode gave 7.97 tok/s on the story. The
control runs used the existing ggml switches and changed the outputs.
The reference retains a separate matrix–vector path for decode.
The smaller tiles were dropped.

The earlier warm-file sweep streamed the GGUF at 32.2 GB/s with four
threads. Reading its roughly 1.09 GB of weights once per token at
27 tok/s would already require about 29 GB/s. This provides a scale
for the available bandwidth on this laptop. [Warm GGUF sweep](lfm3-full-model-prefill-2026-11-28.md#decode-screening)

## Quantized attention at long context

VNNI multiplies unsigned bytes by signed bytes. Before the experiment,
each cache block took the absolute value of the keys and negated the
query bytes corresponding to negative keys. Adding 128 to one operand
allows VNNI to multiply directly. Subtracting 128 times the sum of the
other operand in each four-byte lane gives the same integer dot product.
The first variant biases the queries and shares the correction across
pairs of heads using the same key. The second biases the keys and
precomputes the correction once for each query block, before the loop
over cached positions. Both retain the same floating-point operations
and reduction order around the dot product.

The 8,192-token budget selects Q8_0 for keys and values on the tested
CPU at four threads. The heavier conversation asks for a comparison of
CPU optimization experiments, followed by a testing protocol, with 128
generated tokens per turn. Its first prompt includes the architecture
and Linux guides and the November 28 notes on resource use, CPU
throughput, full-model prefill and CPU saturation. The shorter
onboarding conversation includes the two guides and asks a follow-up
about troubleshooting.

The integration check used a second document conversation, about
deploying and troubleshooting the chat on a low-memory Linux laptop.
It supplied the two guides and the November 28 resource-use and
full-model prefill notes. It used the same context budget and reply
limit as the heavier review.

The variant that computes a correction per key improved decode in all
four pairs and was kept. The integrated benchmark executable matched
the experimental one byte for byte. Each document used two alternating
pairs. The table reports medians for each document and build.

| Conversation | Reference, tok/s | Shared correction, tok/s | Paired changes | First token, initial turn | First token, follow-up | Peak RSS, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU optimization review | 24.03 | 24.23 | +0.37% and +1.36% | 30.52 → 30.63 s | 0.48 → 0.48 s | 1,240 → 1,240 |
| Low-memory deployment | 24.58 | 25.14 | +0.26% and +4.43% | 20.80 → 21.52 s | 0.50 → 0.50 s | 1,220 → 1,220 |

All four pairs produced identical text. The wider spread in the
deployment runs means the +2.30% change between medians is less
representative of an individual run. Wall time for both turns was
41.82 → 41.85 s for the review and 31.88 → 32.39 s for deployment.

Computing the correction per query gave 24.30 versus 24.22 tok/s on
the heavier conversation, with paired changes of +0.23% and +0.40%.
With two 96-token replies to the shorter onboarding conversation,
throughput was 26.33 tok/s for both builds, with paired changes of
+0.61% and −0.64%. All four pairs matched byte for byte.
The per-query variant was dropped.

The integer math of both variants matched a scalar reference across
1.6 million four-byte SIMD lane sums, including signed byte values of
−128. The application smoke test generated two replies in redirected
input at both the 4,096- and 8,192-token budgets with the same follow-up
answer and no context reset.
