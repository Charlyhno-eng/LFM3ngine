# Inference engines for first replies on 26 November 2026

## Local comparison

The i7-1195G7 ran the first reply in a fresh process on each run, with a
4,096-token context and no GPU offload. All variants used the Mini Inference
prompt formatting, sampler, and elapsed time between the first and last
generated token. First-token latency starts after model loading. Peak RSS from
`/usr/bin/time` covers the whole process, including loading. See the
[benchmark guide](benchmarking.md) for the Mars story and the
[first-reply record](decode-first-reply-2026-11-26.md) for both French prompts.

- IK uses the native GCC 13.3 Release/OpenMP production backend with four
  physical cores. The source is `ff96eba` plus the local striped verification,
  longest-suffix lookup, and four-block R8 prefetch changes. Both test binaries
  bypass the prompt-lookup window. The full-vocabulary control also omits
  `mini_ternary_enable_shortlist`.
- PrismML uses the official Ubuntu x64 release libraries for
  [prism-b12232-f702476](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12232-f702476)
  with the Ice Lake CPU library, linked to a temporary build of Mini Inference's
  Prism adapter. The adapter explicitly loads that CPU library, enables Flash
  Attention, and uses the backend's default threadpool polling with strict
  affinity on the first requested logical CPUs. Both packings use mmap. The
  faster screened PQ2_0 configuration uses six threads and extra weight
  buffers for repacking. PTQ1_0 uses four physical cores and mapped weights.
- All variants use the same Bonsai 2 2B checkpoint. IK and Prism PQ2_0 read
  the same local GGUF. Prism PTQ1_0 reads the official denser packing of that
  checkpoint. The SHA-256 prefixes are `d5f01a4ecaf4` for PQ2_0 and
  `36061ad406df` for PTQ1_0. [Bonsai 2 2B model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)

A one-run screen per configuration used the 96-token greedy Mars reply. IK
reached 56.42 tok/s with the application defaults and 54.63 with lookup disabled.
Prism PQ2_0 at four threads reached 31.79 tok/s without repacking and 36.15
with repacking. With repacking at three, six, and eight threads it reached
33.78, 38.65, and 29.29 tok/s. Prism PTQ1_0 reached 29.09 tok/s without
repacking at four threads. With repacking enabled at three, four, six and
eight threads it reached 21.96, 28.52, 26.18, and 21.42 tok/s.

### First-reply confirmation

Each variant ran three times on each prompt. The variants ran serially and
their order rotated each round. Greedy sampling was used for Mars, seed 2026
for the French page-cache explanation, and seed 17 for the French rainwater
guide. The recorded rate is the median. Parentheses give the range.

| First reply | Tokens | IK PQ2_0 with shortlist | IK PQ2_0 full vocabulary | Prism PQ2_0 repacked | Prism PTQ1_0 mapped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mars story | 192 | 56.63 (56.24–57.90) | 50.09 (50.05–51.57) | 37.64 (37.33–37.77) | 26.02 (25.37–28.61) |
| Linux page cache in French | 192 | 55.19 (52.73–67.36) | 52.60 (52.35–63.37) | 37.70 (36.78–37.87) | 25.38 (23.75–25.84) |
| Rainwater collection in French | 256 | 68.66 (66.78–69.55) | 63.21 (56.32–63.38) | 44.03 (43.98–44.03) | 29.22 (28.28–29.46) |

| Variant | Median peak RSS across workloads (MiB) | Median first-token time across workloads (s) |
| --- | ---: | ---: |
| IK PQ2_0 with shortlist | 765.41–765.52 | 0.35–0.38 |
| IK PQ2_0 full vocabulary | 765.45–765.73 | 0.36–0.39 |
| Prism PQ2_0 repacked | 1137.35–1137.45 | 0.81–0.89 |
| Prism PTQ1_0 mapped | 576.36–576.55 | 2.03–2.25 |

Every run generated the requested token count. The text was byte-identical
within each configuration on each prompt and differed across configurations.
These runs establish throughput and repeatability for these prompts. They
provide limited evidence about the quality effects of the shortlist. System
conditions varied during the run, as reflected in the ranges.

Keep IK for CPU throughput. Its shortlist medians were 46–56% higher than
the repacked Prism PQ2_0 medians. With full vocabulary, the same comparison
gave 33–44% higher throughput. Mapped Prism PTQ1_0 had the lowest measured
peak RSS. The Prism experiment used temporary binaries.

## Other engines and techniques

| Candidate | Evidence for first-reply decode | Relevance to this machine |
| --- | --- | --- |
| Mainline llama.cpp on `Q2_0` | The group-64 file supports Bonsai 2 and the November 15 merge adds an x86 VNNI dot product. An open 512-bit follow-up reports 10.12 to 10.70 tok/s on Bonsai 4B on an i5-1145G7. [VNNI merge](https://github.com/ggml-org/llama.cpp/pull/26348) · [512-bit implementation and Tiger Lake test](https://github.com/ggml-org/llama.cpp/pull/32307) | Compatibility candidate. The tests there use a different packing, model size, and memory configuration. |
| PrismML SYCL and Vulkan | Prism has native ternary kernels and Hadamard transforms in both backends. Their faster paths depend on the device. Historical local Vulkan PQ2_0 offload gave 8.44 tok/s on Iris Xe. Prism's new SYCL speedups for the 27B model use a Core Ultra iGPU and a different checkpoint with an MTP head. [Backend matrix](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/BACKEND-SUPPORT.md) · [27B model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF#speculative-decoding-with-the-mtp-head) | Revisit on a target with a newer GPU. Vulkan and SYCL share the Tiger Lake system memory with the CPU. |
| bitnet.cpp, T-MAC, and Vec-LUT | These projects publish CPU ternary kernels, including table lookups and reuse across multiple activation rows. Their published model lists and benchmarks cover other checkpoints. [bitnet.cpp](https://github.com/microsoft/BitNet#supported-models) · [T-MAC](https://arxiv.org/abs/2407.00088) · [Vec-LUT](https://github.com/OpenBitSys/vlut.cpp#supported-models) | Kernel references for the existing engine. IK already uses five-trit AVX-512 lookups. A port needs to retain Bonsai's scales and Hadamard path. |
| OpenVINO GenAI and MLX | OpenVINO documents GGUF loading as a preview with limited model coverage. Prism publishes an MLX Bonsai 2 2B checkpoint for Apple Silicon. [OpenVINO GenAI](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai.html) · [MLX model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-mlx-2bit) | Target-specific alternatives. The published configurations establish no direct performance comparison for Bonsai 2 2B PQ2_0 on this Linux PC. |

The local [graph profile](decode-2026-11-26-followup.md#where-decode-time-goes)
attributes 87.7% of measured single-token graph time to projections and their
barriers. FFN down accounts for 17.6 percentage points. It still uses 34 bytes
per 128 weights in R8. The compact path used by other projections reads 28
bytes, but applying that kernel to FFN down already reduced first-reply speed.
The useful next comparison is a streaming, single-row FFN down microbenchmark
with representative activations and both layouts larger than L3. Measure bytes
read and time before integrating a new unpacking kernel. Intel's BITCOS
packing needs about 1.67 bits per ternary weight in this checkpoint's measured
32.5–32.8% zero range, before scales and indexing. That is smaller than the
R8 codes and larger than the current compact five-trit codes at 1.625 bits.
The extra unpack work must pay for itself on this CPU. [BITCOS paper](https://arxiv.org/abs/2609.16338)

Previous four-core streaming reads on this machine reached 31.4–32.9 GB/s.
At 100 tok/s, traversing all 436.6 MB of packed projections for each token
would demand 43.7 GB/s. This is a bandwidth estimate. The vocabulary shortlist
skips part of the tied projection, and actual memory traffic also includes
state, activations, and other data. A large gain would likely require reading
less per output token or reusing a projection's weights across several output
tokens. [Local bandwidth measurements](README.md#four-worker-decode-compact-qkv-and-memory-bandwidth)

DFlash and DForkTree can propose several new tokens without repeats in the
conversation. DForkTree's published speedups use trained drafters and GPU
verification on Qwen3.5-4B and 9B. Bonsai 2 2B ships without a draft head after
Prism measured a slowdown on everyday prompts. The local Qwen 0.8B draft also
slowed Bonsai 2 2B from 61.25 to 30.05–34.57 tok/s on the first Mars reply.
Mainline's November 23 Gated DeltaNet replay saves speculative state memory.
Its published single-sequence DFlash2 rates were approximately flat. A new
draft experiment should first measure verification with two or three known
correct candidates to bound the potential gain, then test a small Bonsai-trained
draft on held-out first replies if the verification budget allows it.
[DForkTree paper](https://arxiv.org/abs/2611.12356) ·
[Prism 2B draft notes](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf#speculative-decoding) ·
[Local draft experiment](decode-2026-11-26-architectures.md#a-separate-draft-model-and-earlier-layers) ·
[Gated DeltaNet replay](https://github.com/ggml-org/llama.cpp/pull/31669)
