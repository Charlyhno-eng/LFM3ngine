# LFM3 1.7B Q4_K_M decode on Tiger Lake

Tests ran on the Core i7-1195G7 with four physical cores, eight logical
CPUs, and Iris Xe graphics. The machine was on AC power. Both application
builds used CMake Release, native CPU instructions, and the pinned llama.cpp
b11960 backend. Every run used the same 1,099,627,808-byte
`LFM3-1.7B-Q4_K_M.gguf` and a 4,096-token context.

## Natural responses after removing prompt lookup

The engine generates from the model one token at a time. Removing prompt
lookup also removes the associated recurrent rollback snapshots, speculative
logits, and history search. The earlier binary used lookup with the same
four-thread automatic configuration. The revised workload measures ordinary
prose, an explanation in French, and Python code.

Each workload used three interleaved runs per configuration, with 112
generated tokens per run. The story and code used greedy sampling. The
French explanation used seed 2026. The two revised configurations
produced identical output in every run. The earlier binary produced the
same story and different text for the other two prompts.

| Workload | Earlier binary, tok/s | Current build, tok/s | Active polling trial, tok/s |
| --- | ---: | ---: | ---: |
| Science-fiction story | 12.84 (12.80–12.88) | 13.18 (12.92–13.45) | 13.22 (12.85–13.24) |
| Linux page cache explanation in French | 12.42 (12.36–12.48) | 13.26 (13.11–13.41) | 13.36 (13.09–13.49) |
| Python LRU cache implementation | 13.39 (13.23–13.42) | 13.32 (13.27–13.52) | 13.20 (13.11–13.52) |

Values are medians with ranges in parentheses. Compared with the earlier
binary, the current build saved about 15.4 MiB of peak RSS. Median first-token
times for the story, explanation and code were 0.88, 0.92 and 0.86 s,
versus 0.86, 0.93 and 0.86 s previously. Maximum active polling added
CPU work between graph evaluations and produced mixed throughput within
the run-to-run variation. Keep sleep-based waiting and four workers.

To reproduce the current comparison, save the earlier executable as
`reference` and use the command below. For the French run, use
`--seed 2026 --prompt "Explique en cinq paragraphes détaillés comment le cache de pages du noyau Linux accélère la lecture de fichiers, puis illustre le comportement sous pression mémoire."`
For the code run, use
`--prompt "Write a Python implementation of an LRU cache using a hash map and an explicit doubly linked list. Explain the invariants and provide a usage example."`

```sh
python tools/bench_decode.py build-gtk-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --context 4096 \
  --runs 3 --tokens 112 --allow-output-differences
```

The short screening runs below measured 64 or 96 generated tokens. The
reference generally reached 12.9–13.5 tok/s. These measurements are
useful for filtering candidates, with longer alternating trials used
to evaluate smaller differences.

| Trial | Screening result |
| --- | --- |
| Thread count and affinity | Four threads reached 13.15 tok/s. Three, five, six and eight reached 12.57, 12.82, 12.19 and 7.30. Pinning four threads to distinct physical cores reached 12.69. |
| Matrix-vector row scheduling | Round-robin tiles of 96, 256 and 768 output rows reached 12.94, 12.90 and 11.47 tok/s. Contiguous scheduling on five or more workers also reduced throughput. The four-thread contiguous schedule remains the default. |
| Fused feed-forward projections | Sharing a quantized activation across the gate and up projections reached 11.98 tok/s when alternating individual rows and 12.88 with 64-row tiles. Both variants were dropped. |
| Synchronization and activation quantization | A release/acquire barrier, per-worker activation quantization, and skipping the llamafile probes for matrix-vector products each reached 13.09 tok/s. The upstream paths were kept. |
| VNNI kernels | Folding the two integer reductions at the end of the block reached 13.22 tok/s on prose. It reached 12.81 tok/s in a separate French trial, compared with 13.16 for the revised baseline. Sharing activation loads across two, four, and eight output rows reached 11.95, 11.49, and 10.55 tok/s respectively. The upstream kernels were kept. |
| Prefetch and page size | Prefetching one, two and four pages ahead reached 13.00, 12.59 and 12.10 tok/s. An anonymous copy with huge-page advice reached 13.19. The mapped GGUF was kept. |
| Compiler or instruction width | GCC with 512-bit vectorization, Clang, and a build of the hot kernels without AVX-512 reached 13.11, 13.10 and 13.17 tok/s, within the range of the two reference runs at 12.92 and 13.23. The compiler and instruction selection were kept. |
| Alternative backend | The locally available llama.cpp Prism b12232 build did not recognize the LFM3 architecture. |
| Q8 attention cache | 13.57 tok/s in the short screening versus 13.51 for the nearby reference. The generated text changed. The F16 cache was kept. |

The tied embedding and output tensor accounts for about 215 MB of
the 1.09 GB of model tensors. The large projections read their weights
for every decoded token. A separate four-thread sequential read of a
1 GiB buffer achieved 17.71 GB/s here. That puts 13 tok/s in the
range where memory traffic matters, although the read test alone cannot
attribute the remaining decode time.

## Initial four-thread CPU tuning

The reference was the original `build-gtk-verified/mini-inference-bench`
with its automatic two threads. The updated executable used its automatic
four. Each workload used three alternating pairs. Time to the first token
starts at question submission after opening the model. Decode throughput
uses the time between the first and last sampled tokens.

| Workload | Tokens | Reference median (range), tok/s | Updated median (range), tok/s | First token, reference → updated | Matching output pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mars story, greedy | 128 | 11.04 (11.02–11.09) | 12.79 (12.68–13.01) | 1.31 → 0.87 s | 3/3 |
| French explanation of the Linux page cache, seed 2026 | 128 | 10.97 (10.95–10.98) | 12.52 (12.48–12.78) | 1.30 → 0.87 s | 0/3 |

The seeded French run generated a different answer across builds and was
reproducible within each build. The greedy story produced identical text
and token counts. This comparison predates the removal of prompt lookup.

To repeat the Mars comparison, preserve the original benchmark binary and
pass its path as `reference`. For the French run specify that prompt with
`--prompt` and add `--seed 2026`.

```sh
cmake --build build-gtk-verified --target mini-inference-bench --parallel 4
python tools/bench_decode.py build-gtk-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --context 4096 \
  --runs 3 --tokens 128 --allow-output-differences
```

## Changes kept

- Automatic selection uses up to four CPUs within the process's Linux affinity
  mask. The benchmark can override it with `--threads`.
- On x86-64, small CPU pools give each worker a contiguous output-row range
  for single-token matrix-vector products. The dynamic schedule still handles
  batched products. Two alternating 96-token screening runs with four
  threads went from 12.86 to 13.86 tok/s in median.

## Screening

CPU screening used 64–112 generated tokens per run. The Mars story used
greedy decoding. The short French cache explanation also exercised seeded
sampling. The long prompt added roughly 1,200+ input tokens of repeated French
prose ahead of that question. Absolute rates varied across the session.
Peak RSS comes from `/usr/bin/time`.

| Trial | Measured result | Decision |
| --- | --- | --- |
| CPU thread sweep, 96-token Mars | One through six threads reached 4.53, 10.86, 12.87, 12.93, 12.74 and 11.55 tok/s. Eight reached 5.12 tok/s in a run that overlapped an initial build. | Use four in the automatic selection on this machine. |
| CPU affinity | Four threads on four distinct cores reached 12.83 tok/s. Four threads on two cores with SMT reached 12.69. The scheduler could use all CPUs in the default configuration. | Leave placement to Linux. |
| Thread-pool polling | At four threads the isolated 96-token median rose from 12.86 to 13.39. With speculative decoding enabled the 96-token trial fell from 13.32 to 12.68. | Keep sleep-based waiting. |
| Single-token scheduling | Static contiguous ranges reached 13.86 tok/s in the 96-token comparison. Chunks of 256 rows reached 13.50 in a single 64-token run. | Keep contiguous ranges for small x86-64 pools. |
| Repacking | Upstream interleaving reached 13.40 tok/s. Peak RSS rose from about 1,208 to 1,882 MiB. A custom 512-bit VNNI kernel on the interleaved layout reached 13.11 with similar RSS. | Keep mapped weights in their GGUF layout. |
| Native Q4_K and Q6_K kernels | The 512-bit VNNI Q4_K kernel reached 13.86 tok/s in the paired screening. Adding this kernel to the contiguous schedule increased one Mars run from 13.61 to 13.67. The analogous 256-bit version reached 13.38 in an 80-token comparison. Adding Q6_K and vectorized Q8_K activations reached 13.09 and 13.16. Explicit weight prefetch two or four blocks ahead reached 12.07 and 12.29. | Keep the upstream kernels. |
| Copied weights and huge pages | A regular anonymous copy reached 11.34 tok/s. Requesting huge pages for the copy reached 13.70 on an 80-token Mars run, versus 12.97 for the memory-mapped reference in the same sweep. | Keep file-backed mapping so the OS can reclaim and share model pages. |
| Attention cache | The short-prompt rates were 13.51 tok/s with forced Flash Attention and 12.53 with the Q8 cache. On the long prompt the F16 reference, forced Flash Attention, and Q8 cache reached 11.27, 11.68, and 12.28. For Q8 the long first token went from 18.16 to 24.14 s and the greedy text changed. | Keep automatic Flash Attention and F16 caches. |
| Iris Xe with Vulkan | Offloading 8, 16, 24 or all 25 layers reached 9.00, 7.60, 7.73 and 7.05–7.50 tok/s respectively over 80 tokens. The Vulkan build with zero layers offloaded reached 13.01. | Keep CPU execution. |
| Alternative local IK backend | 12.46 tok/s at four threads on the 64-token Mars workload, with a different generated text and about 1,444 MiB peak RSS. | Keep the pinned llama.cpp backend. |

T-MAC provided a reference for lookup-table arithmetic on edge CPUs. The
kernel trials above used the existing Q4_K blocks and VNNI integer dot products.
[T-MAC paper](https://arxiv.org/abs/2407.00088).

## Application checks

Both GTK and terminal builds opened the same local GGUF and answered a
question. On an isolated X11 display, the welcome screen deferred GTK and
the engine module until the default LFM3 was opened. The GTK selector then
switched to an LFM2-350M GGUF and generated a new answer. The terminal
also opened the default model and respected the `MINI_MODEL` override.
Both models passed stop, follow-up, and new-chat checks. The LFM3 model
also passed a 128-token context rollover check.
The LFM2 runs checked compatibility. All throughput measurements above
used LFM3.
