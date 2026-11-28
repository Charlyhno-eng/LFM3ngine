# Direct CPU projection loops

Kept dedicated Q4_K and Q6_K row loops that load weights directly at a width supplied by the tensor. The four-thread native Release runs used LFM3 1.7B Q4_K_M on battery with the powersave governor. The fixed-width variant and combined FFN variant lost throughput in short screening and were dropped. One-thread-per-core pinning and changes to the graph barrier produced mixed results and were also dropped.

On the integrated build, median throughput on the Mars story was 22.78 → 23.16 tok/s, on the Linux page-cache explanation 22.71 → 22.93, and on LRU code 22.65 → 22.82. Median paired improvements were 0.97%, 1.51% and 1.27%. Peak RSS remained near 1,125 MiB. First-token times changed from 0.81 to 0.80, 0.86 to 0.88 and 0.90 to 0.91 seconds. The 8,192-token document tests checked the same kernels under Q8_0 attention.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-parcours-direct-cpu-2026-11-27.md
```
