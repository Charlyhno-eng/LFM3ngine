# Iris Xe offload and larger LFM3 prompt batches

The engine now processes up to 512 LFM3 prompt tokens per batch, up from 64.
This reuses the weights across more input tokens when processing the question.
Each output token still uses the full model and vocabulary. The larger batch
is selected automatically for LFM3. LFM2 and LFM2 MoE use 64. Cancellation is
checked between prompt batches as well as between generated tokens. A larger
prompt batch can take longer to complete after cancellation.

## Conditions

All inference runs used LFM3 1.7B Q4_K_M in `mini-inference-bench` on the
i7-1195G7 with a warm GGUF, four decode threads, a 4,096-token F16 context,
and the normal sampler with seed 2026. The laptop was on AC with the balanced
profile. Builds used native GCC 13.3 Release and llama.cpp b11960, with file
mapping for the weights. The reference used the previous 64-token batch.

## Decode screening

The Vulkan build used the Iris Xe GT2 with Mesa 25.2.8. The LFM3 cartographer
story used a 64-token limit for these screening runs.

| Configuration | Decode tok/s | First token |
| --- | ---: | ---: |
| CPU reference | 26.25–26.38 | 0.54–0.55 s |
| Vulkan, 8 layers | 18.08 | 1.45 s |
| Vulkan, 16 layers | 16.82 | 1.29 s |
| Vulkan, 25 layers | 17.81 | 1.08 s |
| CPU with repacked weights | 24.14 | 0.60 s |

The CPU path was kept. CPU weight repacking also raised peak RSS from about
1,116 to 1,798 MiB. Both Vulkan and repacking produced different text on the
short story.

A read-only microbenchmark swept the warm GGUF 16 times using contiguous
per-thread ranges and native 512-bit vector loads. It measured 25.79 GB/s at
two threads, 32.17–32.25 at four, 30.23 at six, and 28.98 at eight. At
27 tok/s the model's roughly 1.09 GB of weights represent about 29 GB/s of
weight reads if the weights are read once per token. The sweep gives an
order of magnitude for memory bandwidth and excludes inference arithmetic.

A separate prototype ranked the vocabulary with a two-bit approximation
of the output projection and rescored the shortlisted tokens with the
original weights. It reached 31.22 tok/s versus 26.40 in a 112-token story
screen and produced identical text in that run. Its shortlist could omit
good candidates on other inputs. It was dropped to keep full-vocabulary
scoring.

## Prompt batching

The short prompt asked for a French explanation of the Linux page cache.
The medium prompt asked for a maintainer-oriented summary of
[`docs/architecture.md`](../architecture.md). The long prompt requested an
onboarding guide using that document and [`docs/linux.md`](../linux.md).
First-token time starts when the loaded model receives the question.

Screening compared batches of 128, 256, 512 and 1,024 tokens. On the long
prompt they took 7.86, 7.62, 7.33 and 7.35 seconds to first token,
respectively, against 8.54–8.57 seconds for 64. Batch 1,024 increased peak
RSS further. The 512-token batch was retained. Using six or eight threads
for 256-token prefill and reusing tiled activations across projections
were also screened. The latter required backend workspace and scheduling
changes and was dropped.

The final comparison alternated two runs per configuration and prompt with a
16-token output limit. Values are medians. Peak RSS includes the mapped weights.

| Prompt | First token, 64 | First token, 512 | Delay reduction | Peak RSS increase |
| --- | ---: | ---: | ---: | ---: |
| Short explanation | 0.570 s | 0.495 s | 13.2% | 6.8 MiB |
| Architecture summary | 2.935 s | 2.495 s | 15.0% | 60.4 MiB |
| Onboarding guide | 8.315 s | 6.910 s | 16.9% | 60.4 MiB |

In a separate alternating comparison with 128 generated tokens, decode
throughput stayed within 0.4% on each of three prompts. Values are medians of
two runs per configuration and prompt.

| Reply | Decode tok/s, 64 | Decode tok/s, 512 |
| --- | ---: | ---: |
| Cartographer story | 27.31 | 27.40 |
| Linux page cache explanation | 27.19 | 27.23 |
| Python LRU implementation | 27.12 | 27.13 |
| Harmonic mean | 27.20 | 27.25 |

Repeated runs of the same configuration reproduced the same text. The long
prompt produced the same first 16 tokens for both batch sizes. Text differed
in the other comparisons at the same seed. Changing batch boundaries can
change floating-point rounding during prompt processing.

To reproduce the comparison, build `mini-inference-bench` with each value of
`LFM3_PREFILL_BATCH` in `src/engine.c`. Run each build with the same prompts
and record the benchmark's first-token and throughput metrics plus peak RSS
from GNU `time`.

```sh
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
question=$(printf '%s\n\n%s\n\n%s' \
  'Write a detailed onboarding guide from the architecture and usage notes below. Explain how to test recovery after a failed model load, how to stream replies, and how to interpret the benchmark.' \
  "$(cat docs/architecture.md)" "$(cat docs/linux.md)")
/usr/bin/time -f 'Peak RSS %M KiB' ./build/mini-inference-bench \
  --model "$model" --context 4096 --threads 4 --seed 2026 --max-tokens 16 \
  --prompt "$question"
```

The terminal welcome screen used 2,932 KiB RSS with neither the engine nor
the GGUF mapped. An interactive check covered failed model selection,
queuing a question while the default model loads, streaming metrics, stopping,
and resetting the chat. The benchmark also completed three turns and reset
the conversation as needed with a 128-token context budget.
