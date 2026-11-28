# CPU throughput reference and architecture experiments

The native GCC 13.3 Release benchmark used llama.cpp b11960, LFM3 1.7B Q4_K_M, four threads and natural replies. Medians were 23.84 tok/s for the greedy Mars story, 23.12 for a seeded French page-cache explanation and 24.13 for greedy LRU code. First-token medians ranged from 0.56 to 0.61 seconds and peak RSS was approximately 1,128 MiB.

## Block verification

A probe evaluated known token positions in batches to estimate the verifier budget. No drafting or state-restoration costs were included.

| Trace | 1 position, tok/s | 2 positions, tok/s | 4 positions, tok/s |
| --- | ---: | ---: | ---: |
| Story | 24.51 | 39.29 | 48.64 |
| Explanation | 24.34 | 40.55 | 48.83 |
| Code | 24.50 | 39.89 | 48.90 |

The report reviewed Kinetic, Strata, Basalt, T-MAC and layer-skipping drafts. LFM3 is dense and its GGUF exposes no multi-token prediction head. Its recurrent convolution state and both sliding-window and global attention caches must be checked when evaluating block verification. No code changes were integrated in this reference study. [CPU speculation results](lfm3-cpu-speculation.md)

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/reference-cpu-2026-11-27.md
```
