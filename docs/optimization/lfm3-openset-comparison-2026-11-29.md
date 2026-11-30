# CPU Benchmarks inspired by OpenSet LLM

## Correspondence between the two engines

OpenSet publishes its throughput for Ternary-Bonsai-2-27B, based on Qwen and served with
its PTQ1_0 kernels and a multitoken prediction head (MTP). LFM3ngine uses the GGUF
LFM3 1.7B Q4_K_M, whose tensor directory contains 136 Q4_K, 18 Q6_K and 133 F32 tensors.
The GGUF and the LFM3 loader of this version do not provide an MTP head. Both engines
therefore have different loads, even when decoded on CPU. [OpenSet LLM, review reviewed](https://github.com/opensetlabs/openset-llm/tree/d47281c2c63a0c95e807def18d93d6279da15aca)

- **Projections.** The VNNI core of the OpenSet fork divides the weights into 16-line
  panels. The prototype applies to eligible multiplications in token decoding, first
  for Q4_K alone, then for Q4_K and Q6_K. It keeps the loading and pre-filling of
  LFM3ngine. The panels are built for first use and kept in RAM. The optional Q6_K
  quantization to Q4_K is disabled. [OpenSet cores Q4_K and Q6_K](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/kernels/x1-q4k.inc)
- **Attention.** LFM3ngine already shares the readings of the K/V cache between four
  query heads. A control uses the original per-head ggml attention, with the same
  cache format. The other variant is inspired by the L2 preload of OpenSet. It preloads
  the next 16 K/V positions in each group of 16 positions in existing F16 and Q8_0
  paths. [OpenSet attention kernel](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/kernels/attn-fast.inc)
- **Speculative decoding.** OpenSet's head comes from a compatible Qwen model. No
  porting was measured. The previous experience on LFM3 used the model itself to offer
  tokens and had slowed down decoding. [MTP assembly of OpenSet](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/scripts/graft_mtp.py)
  · [LFM3ngine's speculative experience](lfm3-cpu-speculation.md)
- **Multi-request throughput and prefix reuse.** The first is the cumulative rate
  between conversations. The second reduces the pre-fill time. The benchmark already
  reuses the context between two turns and chronometers the decoding of the
  conversation. [OpenSet documentation](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/README.md)

## Full engine replacement

The OpenSet script for the `d47281c` revision applies its ten patches to the PrismML
`e3de715` fork, dated October 13, 2026. This fork contains LFM2 and LFM2-MoE. The LFM3
support arrived in llama.cpp upstream after this revision. [PrismML Review](https://github.com/PrismML-Eng/llama.cpp/tree/e3de715222b2667c54a267441159a5729f11155e)
· [Addition of LFM3 to llama.cpp](https://github.com/ggml-org/llama.cpp/pull/31252) The
default branch tree of PrismML, consulted at `43f31f400`, also contains the LFM2 and
LFM2-MoE files and no LFM3 model file. [PrismML Model Tree](https://github.com/PrismML-Eng/llama.cpp/tree/43f31f400/src/models)

The exact OpenSet server was compiled as a native Release, with the static configuration
of its installer. Launched locally with `llama-server -m "$model" -ngl 0 -t 4 -c 4096 --host 127.0.0.1`, it exited with status 1 and the `unknown model architecture: 'lfm3'`
message. The LFM3ngine benchmark, compiled with the fork headers and linked to its
fixed static libraries, gave the same error. No token was generated.

## Benchmark setup

Intel Core i7-1195G7, four physical cores with AVX-512 VNNI and VBMI, Linux 6.8.0-147,
governor `powersave` and `balance_performance` preference. Native release binaries use
GCC 13.3 and llama.cpp b11960, from LFM3ngine `cfd80f8`. All passages open the same
local GGUF of 1,099,627,808 bytes, with pages of the file already in cache, four
threads, one conversation per process, seed 2026 and default sampling. Configurations
pass in series and their order rotates.

The short scenarios include the Martian story, the explanation of the Linux page cache
and the SQLite task queue of the Kinetic study. The context is 4,096 tokens with the F16
cache and a limit of 96 tokens per answer. The documentary scenario provides the
architecture and usage guides and then requires a diagnostic procedure. It reserves
8,192 tokens of context with the Q8_0 cache and 128 tokens per response. [Questions from the Kinetic study](kinetic-cpu-comparison-2026-11-29.md#prompts)

The rate of a conversation combines the intervals between the first and last token of
each response. The times at the first token come from the benchmark after opening the
model. The maximum RSS comes from GNU `time` and includes the pages of the mapped GGUF.
The full outputs of the conversations are compared by SHA-256.

## Porting the full attention kernel

The prototype loads the same model with LFM3ngine, and then applies the complete
`attn-fast.inc` kernel of OpenSet to the F16 cache. It resumes its 32-position tiles,
its vectorized softmax and its K/V head distribution and context segment. The
adaptations connect the kernel to the graph and provide the required working memory for
partial results. The Q8_K from OpenSet format requires head dimensions that are multiples of 256,
while LFM3 uses 128 here. The current Q8_0 kernel therefore stays outside this comparison. [OpenSet kernel source](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/kernels/attn-fast.inc)

The documentary scenario uses the same input text as the first study, with a context of
4,096 tokens in F16 and two responses of 128 tokens. Variants apply the kernel to
pre-filling, decoding or both. Short essays repeat sections at 96 tokens with 4,096
context tokens. A Release compilation with link editing optimization (LTO) serves as an
independent track. An AVX-512 prototype accelerates the search for candidates among the
exit scores, keeping the order of examination of scores that can enter the pile.

### Document-based conversation in F16

Two series in reverse order. All responses reach 128 tokens. Throughput differences are
matched medians and their ranges, and the other columns give medians per variant.

| Configuration | Throughput | Paired difference (min. to max.) | First token | Total duration | max RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM3ngine | 25.47 tok/s | — | 7.68 s | 18.29 s | 1,200 MiB |
| OpenSet kernel decoding | 25.73 tok/s | +1.07 % (−1.67 to +3.80 %) | 8.14 s | 18.66 s | 1,200 MiB |
| OpenSet kernel pre-filled | 26.01 tok/s | +2.18 % (−0.46 to +4.83 %) | 8.02 s | 18.34 s | 1,202 MiB |
| OpenSet kernel on both phases | 25.68 tok/s | +0.86 % (−1.09 to +2.82 %) | 7.75 s | 18.20 s | 1,202 MiB |
| LTO Compilation | 25.90 tok/s | +1.72 % (−0.46 to +3.90 %) | 8.13 s | 18.55 s | 1,200 MiB |

The kernel gains change from one pair to another. Its three variants change the text on
both pairs. The OpenSet kernel uses F32 accumulation for cache values and a softmax per
tile. The current F16 kernel retains the order of operations of llama.cpp. The porting
remains experimental. The LTO compilation has reproduced the reference text.

### Short conversations in F16

Six matched series, two for the narrative, Linux and SQLite. All responses reach 96
tokens.

| Configuration | Throughput | Paired difference (min. to max.) | First token | Total duration | max RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM3ngine | 27.20 tok/s | — | 0.50 s | 8.00 s | 1,125 MiB |
| OpenSet kernel decoding | 27.07 tok/s | −0.63 % (−1.35 to +1.12 %) | 0.49 s | 8.02 s | 1,125 MiB |
| LTO Compilation | 27.13 tok/s | −0.30 % (−0.91 to +0.54 %) | 0.50 s | 7.98 s | 1,125 MiB |
| Search AVX-512 in scores | 27.29 tok/s | +0.35 % (−0.55 to +1.09 %) | 0.50 s | 7.98 s | 1,125 MiB |

The OpenSet kernel changes the text in all six cases. The LTO compilation and the
AVX-512 search keep the texts in all six cases. LTO and AVX-512 search are discarded due
to the matched deviations.

## Setting the context on the current engine

The same LFM3ngine binary has been relaunched with budgets of 4,096 and 8,192
tokens. On this CPU and four threads, the first setting uses the F16 cache and the
second the Q8_0 quantized cache. The standard document is tested twice. The extended
document adds the [pre-filled note](lfm3-full-model-prefill-2026-11-28.md) to both
guides and is tested once. Both questions and the seed are identical for both
configurations of each pair.

| Document | 4,096 F16 → 8,192 Q8_0 | Paired difference | RSS max F16 → Q8_0 |
| --- | ---: | ---: | ---: |
| Two guides | 26.02 → 26.24 tok/s | +0.86% (+0.46 and +1.25 %) | 1,200 → 1,187 MiB |
| Two guides and a technical note | 25.24 → 25.66 tok/s | +1.67 % | 1,231 → 1,204 MiB |

The median gain of the three pairs is +1.25%. RSS savings ranging from 12 to 27 MiB
relate to the pages actually affected. The total duration increases by 0.40 s on one
pair and decreases by 0.13 s and 0.21 s on the other two. Both responses reach 128
tokens in each trial. The text differs between F16 and Q8_0 in the three comparisons.
The tests measure throughput, latency and memory. The quality of the answers was not noted.

This setting is available for the cat from the root of the repository.

```sh
MINI_CONTEXT=8192 ./build/LFM3ngine
```

## Q4_K and Q6_K panels

Two sets of three configurations per scenario give six paired comparisons for each
variant. The overall throughput is the median of the six conversations, and the matched
deviation is the median of the 6 alternative/reference ratios, minus 1.

| Configuration | Story, tok/s | Linux, tok/s | SQLite, tok/s | Global, tok/s | Paired difference (min. to max.) | Median peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LFM3ngine, GGUF mapped | 26.51 | 27.06 | 27.02 | 27.03 | — | 1,124 MiB |
| OpenSet panels Q4_K | 23.35 | 23.77 | 23.22 | 23.62 | −12.44 % (−15.22 to −11.27 %) | 1,826 MiB |
| OpenSet panels Q4_K + Q6_K | 22.09 | 21.99 | 22.03 | 22.03 | −18.32 % (−19.01 to −15.24 %) | 2,183 MiB |

In the second turn, once the panels have already been constructed, the difference is
-7.84% and -11.79%. The median time at the first token of the first turn is 0.49 s on
the reference, 0.50 s with the panels Q4_K and 0.81 s with both formats. The total
duration of the two turns is increased from 8.04 s to 9.08 s or 10.00 s. The two
variants produce a different text from the reference in each of the six conversations,
for the same number of tokens. OpenSet reports a different floating order in its cores
of the draft. Both variants were ruled out.

## Attention with F16 and Q8_0 caches

Three series compare the three configurations of the documentary conversation. They use
the same binary instrumented and the same cache format. The cluster gain compares the
group version to the head-by-head path. The gap from preload compares its addition to
the cluster path.

| Comparison | Median throughput before → after | Paired difference (min. to max.) | Median peak RSS before → after |
| --- | ---: | ---: | ---: |
| F16, head per head → four grouped heads | 26.92 → 27.16 tok/s | +1.07 % (+0.73 to +1.24 %) | 1,125 → 1,125 MiB |
| F16, four bundled heads → with L2 preload | 27.16 → 27.17 tok/s | −0.21 % (−1.93 to +1.90 %) | 1,125 → 1,125 MiB |
| Q8_0, head per head → four grouped heads | 25.17 → 26.43 tok/s | +4.99 % (+2.22 to +5.11 %) | 1,187 → 1,187 MiB |
| Q8_0, four grouped heads → with preload L2 | 26.43 → 26.07 tok/s | −1.27 % (−1.32 to −0.34 %) | 1,187 → 1,187 MiB |

In F16, two sets of three configurations per scenario give six pairs for each
comparison. The small difference between the raw medians with and without preloading is
inversely after matching the passages. The median duration of both turns is 8.04 s head
per head, 7.98 s with clustering and 7.99 s with clustering and preloading.

The responses of a conversation are identical between the three configurations of
attention, with the same number of tokens. In Q8_0, the median delay at the first token
of the first turn remains close to 8.1 s. The grouping increases the median duration of
the conversation from 18.80 s to 18.33 s. The addition of preloading it to 18.47
s. The current engine retains clustering on both formats. The experimental preloading is
ruled out.

## Reproducing the Reference

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target LFM3ngine-bench --parallel 4
/usr/bin/time -f 'RSS max %M Kio | durée %e s' \
  ./build/LFM3ngine-bench --model "$model" -t 4 -c 4096 -n 96 -s 2026 \
  -p "$first" -p "$second"
```

Set `model` to the local GGUF and inform the two questions of conversation in `first`
and `second`. For the documentary scenario, use `-c 8192 -n 128` and add the content of
`docs/architecture.md` and then `docs/linux.md` after "Documentation:", by bringing the
spaces and returns back to line to a single space between words.

> Write a maintainer onboarding guide based on the following project documentation.
Cover the build, model loading, terminal workflow and lifecycle of an answer. Write in
paragraphs, with specific commands and concrete details. Documentation:

> Based on the same documentation, write a checklist for diagnosis a model that opens
successfully but appears to stall during an interactive reply. Explain what to inspect
and how to reproduce with directed input.
