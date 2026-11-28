# C sampler and attention kernels

The sampler now keeps the largest logits in a bounded C min-heap and sorts
the shortlist after applying the repeat penalty. It still uses llama.cpp
for the penalty, temperature, and seeded draw. The grouped F16 and Q8_0
attention kernels moved to C with the same SIMD operations and reduction
order. Both changes were kept.

## Benchmark conditions

The reference executable was saved from the `ed934b3` build. Both binaries
used Release, GCC 13.3, native instructions, llama.cpp b11960 and LFM3 1.7B
Q4_K_M on the Core i7-1195G7. Each executable answered the same three
questions in one conversation with four threads, seed 2041 and a limit of
128 generated tokens per reply. Three paired runs were made per context,
alternating execution order.

| Context | Turn | Reference, tok/s | C port, tok/s | First token, reference → C port |
| --- | --- | ---: | ---: | ---: |
| 4,096 (F16) | Linux page cache | 26.51 | 26.43 | 0.49 → 0.50 s |
| 4,096 (F16) | Cartographer story | 27.16 | 26.29 | 0.18 → 0.17 s |
| 4,096 (F16) | C line reader | 26.25 | 26.28 | 0.19 → 0.18 s |
| 8,192 (Q8_0) | Linux page cache | 27.28 | 27.25 | 0.50 → 0.49 s |
| 8,192 (Q8_0) | Cartographer story | 27.04 | 27.21 | 0.18 → 0.18 s |
| 8,192 (Q8_0) | C line reader | 27.22 | 27.24 | 0.18 → 0.19 s |

The table reports per-turn medians. All 18 paired replies matched byte for
byte and generated 128 tokens. The F16 story's throughput fell by 3.2% on
the medians, with variability across the three pairs. The Q8_0 runs used a
larger context budget with short prompts and do not measure the effect of
filling the context.

```sh
model=/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf
./build/mini-inference-bench --model "$model" --context 4096 --threads 4 \
  --seed 2041 --max-tokens 128 \
  --prompt 'Explain how Linux uses a page cache and illustrate it with a practical example.' \
  --prompt 'Write a short scene about a cartographer who discovers a missing island.' \
  --prompt 'Show a C function that reads a line safely and explain its error handling.'
```

Repeat with `--context 8192` for the Q8_0 configuration.
