# November 30 LFM3 CPU throughput campaign

The trials use LFM3 1.7B Q4_K_M on a Core i7-1195G7 on Linux, with the balanced profile
and cached model file. LFM3ngine prototypes start from `f1d9567` and include the
local change already present in the sampler. Builds use GCC 13.3 as native release and
llama.cpp b11960. Trials run in series.

The throughput is measured after the first token. The throughput deviations are the medians of
the differences matched on the same set and the same seed. LFM3ngine outputs are compared
byte for byte. For the server, the comparison relates to the identifiers of the received
tokens. The LFM3ngine measurements distinguish the delay at the first token and the peak RSS
provided by GNU time.

## Internal Projections and Vocabulary

Six pairs of 160 tokens with four threads and a F16 context of 4,096 tokens alternate
the order of passage. The instructions require an explanation of Linux memory, a lighthouse story and a SQLite task queue. The sampler is that of the cat, with seeds 2026
and 711. The reference reaches 30.05 tok/s in median and a median peak RSS of 1,185 MiB.

| Prototype isolated | Median, tok/s | Paired difference, tok/s | Scope, tok/s | Pairs up | Text identical | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Two independent VNNI batteries in Q4_K, then full sum | 30.05 | +0.12 | −0.22 to +0.19 | 4/6 | 6/6 | Dropped |
| 2-bit codes aligned on 64 bytes and scales stored separately | 29.80 | −0.04 | −0.47 to +0.33 | 3/6 | 6/6 | Dropped |

Both prototypes have median RSS peaks that vary by less than 1 MiB.

The dynamic shortlisting was recalculated after the first prototype had been corrected,
the threshold of which prevented the reduction of the number of candidates. The measured
version removes from the heap the 256 lowest scores per thread and then reduces the
recalculation to 256 lines if the gap between the best and last score of the retained
group reaches 0.75. It is limited to 256 lines in the 3,840 passages of instrumented
workers. On six new pairs, the reference reaches 30.16 tok/s and the prototype 30.20
tok/s. The median paired difference is +0.01 tok/s, with a range of −0.26 to +0.97,
three wins out of six and six identical outputs. A separate audit recalculated the Q6_K
scores of the withdrawn candidates on 480 steps. Of these, 21 reached the top 50
threshold among the candidates retained and 252 that of the top 114, before the repeat
penalty. The current shortlisting is maintained.

The GGUF contains about 716MB of Q4_K tensors and 159MB of Q6_K tensor in the inner
layers. By adding the codes and scales of the fast projection and the 2,048 Q6_K lines
preselected, we obtain approximately 0.95GB of weight data per token, or about 28GB/s at
30 tok/s if each byte is read once. Scanning prior to 32.2GB/s gives an order of
magnitude. The hardware meters were inaccessible on this session. [Scan the mapped file](lfm3-full-model-prefill-2026-11-28.md#decode-screening)

In an instrumented passage of 192 tokens on Linux, the main thread passed about 23 ms
per token in Q4_K projection calls, 5 ms in internal Q6_K calls and 3.5 ms in the output
projection. The instrumentation is separated from matched measurements. These times
include waiting for the main thread in instrumental calls. They set the cost of
operations without measuring the saturation of memory channels.

## Speculative decoding

The server llama.cpp `074f1f3f` is compiled as a native release and listened to on a
local Unix socket. The main model is the same GGUF LFM3 1.7B Q4_K_M. The reference and
variants use four threads, no layer offload, a context of 4,096 tokens, a deactivated
prefix cache and a conversation. Two reverse-order passages measure up to 96 tokens in
greedy selection on the three short instructions. DSpark drafts are in Q8_0 or Q4_0.
The second occupies approximately 186 MiB of tensors and comes from the quantization
of the F16 file. [Server Source](https://github.com/ggml-org/llama.cpp/tree/074f1f3f730c1d17f34645d62c1859c74bedbdd8)
· [Drafts DSpark](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark-GGUF/tree/8eb1b8ae46f7186c76cdaf861feff39ab150163d)

| Variant | Median, tok/s | Paired difference, tok/s | Scope, tok/s | Proposals accepted | Identical suites |
| --- | ---: | ---: | ---: | ---: | ---: |
| Server without draft | 24.87 | — | — | — | — |
| DSpark Q4_0, 1 proposal | 23.91 | −1.03 | −6.99 to −0.21 | 174/394 (44.2 %) | 2/6 |
| DSpark Q8_0, 1 proposal | 22.95 | −1.89 | −7.73 to −1.22 | 178/390 (45.6 %) | 2/6 |
| DSpark Q4_0, 2 proposals | 20.68 | −4.14 | −11.06 to −1.51 | 216/696 (31.0 %) | 2/6 |
| DSpark Q8_0, 2 proposals | 20.09 | −4.72 | −11.28 to −3.44 | 216/696 (31.0 %) | 2/6 |

The 24 pairs are down. In the same three 96 tokens, `LFM3ngine-bench` is down 28.84
tok/s in the median. DSpark acceptance rates vary by set, with the highest losses on the
Linux explanation. The gain of block verification remains lower than the cost of draft
in these configurations. The track is ruled out for application. The DFlash Lottolabs
draft remains out of this campaign, as its author provides a runtime MLX and no GGUF
export. [DFlash draft sheet](https://huggingface.co/Lottolabs/LFM3-1.7B-DFlash-Drafter)

## Threads, preloading and Iris Xe

The LFM3ngine tests on the number of threads and affinity use one pair per set, 128 tokens
and the seed 2026. The reference of this series reaches 30.18 tok/s. The accelerated
projection active at four threads. Comparisons with three, six and eight threads thus
measure the effect of the adjustment on the output extension and on the internal kernels.

| LFM3ngine Configuration | Median, tok/s | Paired difference, tok/s | Decision |
| --- | ---: | ---: | --- |
| Four threads fixed to the four physical cores via `taskset` | 30.16 | −0.02 | Maintain Linux-managed affinity |
| Three threads | 25.54 | −4.64 | Keep four threads by default on this CPU |
| Six threads | 24.93 | −5.26 | Keep four threads |
| Eight threads | 20.65 | −9.50 | Keep four threads |
| Software preload disabled | 29.22 | +0.02 | Keep preloading |

The preload uses 160 tokens and a separate reference at 29.37 tok/s. Its three
differences range from -0.15 to +0.16 tok/s. The outputs are identical for these tests
of affinity, threads and preloading.

The Iris Xe tests use the same server as DSpark, with three 96 token responses and chat
sampling parameters. The CPU server without repacking reaches 24.84 tok/s. The
eight-layer transfer gets 17.64 tok/s (−7.20 tok/s paired) and the full transfer reaches
17.57 tok/s ( -7.29 tok/s matched). Token identifiers differ on the three responses in
both configurations. The CPU engine is kept.

A separate control explicitly disables the Vulkan device and the host buffers of the GPU
by `--device none --no-host`. By activating the repacking, the server allocates 682.51
MiB `CPU_REPACK` buffers. The median throughput increases from 23.68 to 24.00 tok/s
(+0.32 tok/s paired on three instructions). The peak RSS increases from 1,287 to 1,961
MiB. The engine keeps the weights mapped.

## Attention with a long history

The test replaces the scalar calls to `expf` of the Q8_0 kernel with the SIMD
approximation of ggml for the four heads of the same group. It preserves the reading of
the keys and values Q8_0. The instructions are based on the project guides and reports,
with 128 tokens measured at the standard sampler and seed 2026. The first tests include
about 6,900 and 14,800 tokens of documents. The 32,768 scenario distributes
approximately 30,600 tokens of documents between two turns to meet the limit of 65,536
bytes per question. The 32,768 throughput is that of the second turn response.

| Budget | Reference Q8_0, tok/s | exponential SIMD, tok/s | Difference, tok/s | Reference Peak RSS, MiB | Text identical |
| --- | ---: | ---: | ---: | ---: | --- |
| 8,192 | 26.39 | 26.70 | +0.31 | 1,310 | No |
| 16,384 | 21.97 | 22.37 | +0.40 | 1,419 | No |
| 32,768 | 15.75 | 16.10 | +0.35 | 1,634 | No |

The prototype improves the throughput of the three measured responses. At each budget,
the output diverges with the same seed and the delay at the first token varies from 0.05
s or less. The peak RSS varies by less than 1 MiB. The SIMD variant is ruled out. The
gain in the second turn of the longest scenario reduces the total duration of the two
rounds from 256.62 to 256.34 s.

Control F16 to 32,768 reached 16.92 tok/s in the second turn (+1.17). The peak RSS
increased from 1,634 to 1,945 MiB, the delay in the first token of the second turn from
154.23 to 157.68 s and the duration of the two rounds from 256.62 to 261.24 s. The
current Q8_0 cache is kept for long historical periods.

## Review

The engine of the application keeps its current settings and kernels. The throughput changes
on short projections vary from one shift to another. On long contexts, the measured
gains are accompanied by different outputs or an increase in memory and total time. The
cat without arguments passed a test with a question, follow-up and a new question after
`/new`.

## Reproduction

Compile the benchmark in Release and explicitly pass the model. Alternate the reference
and prototype with the same set-up and seed. The short trials repeat the Linux question
below, a science fiction story on a watchmaker in a lighthouse before a storm and a
Python implementation of SQLite task queue with two workers.

```sh
cmake --build build --target LFM3ngine-bench -j 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
question='Explains in depth how Linux decides which memory pages to dump under pressure. Develops with a concrete example that contrasts anonymous pages with those associated with files.'
/usr/bin/time -f '%M Kio | %e s' ./build/LFM3ngine-bench \
  --model "$model" -t 4 -c 4096 -n 160 -s 2026 -p "$question"
```

The log files, test scripts and raw measurements of the session are in
`/tmp/mini-campaign.Y6uG60`. Server options take over the [DSpark protocol](lfm3-dspark-cpu-2026-11-29.md#reproduction) with 96 tokens, repacking disabled
for speculation and blocks of one or two proposals.
