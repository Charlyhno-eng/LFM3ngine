# LFM3 memory allocation and CPU placement

Linux now allocates CPU-owned GGML buffers of 2 MiB and above with private
anonymous mappings. Zeroing these mappings discards their resident pages with
`MADV_DONTNEED`. Unwritten attention-cache pages can share the kernel's zero
page, and first writes allocate private pages. Smaller buffers and builds
configured for HBM use the existing allocator. Allocation or page discard
failures fall back to aligned allocation or explicit zeroing, respectively.
GGUF weights stay in their file-backed mapping.

The attention cache keeps its 4,096-token default capacity and F16 precision.
The memory savings depend on how much of the cache a conversation touches.
Resetting a conversation returns its resident cache pages to Linux. In GTK the
inference worker performs that reset as soon as the user selects **New chat**.

## Benchmark

The terminal benchmark used LFM3 1.7B Q4_K_M on an i7-1195G7 with four physical
cores and eight logical CPUs, on AC power. The reference revision was
`78bf1ae`. Both binaries used Release, GCC 13.3.0, native CPU instructions
and llama.cpp b11960. Linux 6.8 used the `powersave` governor. The model file was
warm in the page cache. Each prompt used three interleaved pairs of 112
generated tokens and a 4,096-token context. The story and code used greedy
sampling. The French explanation used seed 2026. Peak RSS comes from
`/usr/bin/time`.

| Workload | Reference tok/s, median (range) | Updated tok/s, median (range) | Median first token, before → after | Median peak RSS, before → after |
| --- | ---: | ---: | ---: | ---: |
| Mars story | 12.81 (12.56–13.08) | 12.82 (12.19–12.87) | 0.87 → 0.86 s | 1,208.4 → 1,125.2 MiB |
| French explanation of the Linux page cache | 13.05 (12.69–13.40) | 13.15 (12.87–13.28) | 0.97 → 0.92 s | 1,208.0 → 1,125.3 MiB |
| Python LRU cache | 13.17 (12.98–13.26) | 13.12 (13.02–13.16) | 0.89 → 0.91 s | 1,208.3 → 1,125.2 MiB |

Peak RSS fell by about 83 MiB (6.9%). Median throughput changes ranged from
−0.4% to +0.8%, within the observed run-to-run variation. All nine pairs
produced matching text and token counts. Keep the demand-paged allocator.

## CPU screening

Two interleaved runs per configuration generated 96 tokens for the story and
the French explanation. Values are medians in tokens per second.

| Configuration | Mars story | French explanation | Decision |
| --- | ---: | ---: | --- |
| Demand-paged buffers, scheduler placement | 12.76 | 12.99 | Keep |
| Restrict workers to four CPUs on distinct physical cores (`taskset -c 0-3`) | 12.81 | 12.78 | Drop |
| Write the matrix-vector dot products directly into the destination | 12.91 | 12.68 | Drop |

An 80-token story restricted to CPUs `0,1,4,5` used two physical cores with
SMT. Two, three and four workers reached 11.00, 11.72 and 12.38 tok/s
respectively. Automatic selection continues to use up to four allowed
logical CPUs.

A separate screening run per configuration generated 64 tokens after a long
prompt that asked for an experimental plan based on the earlier benchmark
notes. Decode used four workers in all three runs. Increasing the prompt
processing pool from four workers to six or eight raised first-token latency
from 22.38 s to 25.44 or 39.38 s. Decode reached 11.27, 10.43 and 10.97 tok/s
respectively, with matching output. Keep four workers for prompt processing
and decode.

## Verification

On the engine test with the long prompt, anonymous RSS was 139.4 MiB after
the first answer and 73.6 MiB after resetting the conversation. The test
covered stopping generation, continuing the same chat, replaying the prompt
after reset and rolling over a 128-token context. The terminal application
also generated a reply and handled a follow-up in the same process.

On an isolated Xephyr display, the X11 welcome screen had a median RSS of
2.12 MiB across five launches sampled after three seconds. Its process
mapped neither GTK nor the inference module until opening the model.
In GTK, **New chat** dropped anonymous RSS by 2.32 MiB after a short reply,
before the next question.

## Reproduction

Save the previous benchmark executable and compare it with the updated build.
The comparison verifies that the generated text and token count agree.

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
python tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --context 4096 \
  --runs 3 --tokens 112
```

The other workloads use the French and Python prompts from the earlier
benchmark notes. [Decode benchmark notes](lfm3-q4-k-m-decode.md)

To measure peak RSS, prefix a direct `mini-inference-bench` invocation with
`/usr/bin/time -f '%M'`. The reported value is in KiB.
