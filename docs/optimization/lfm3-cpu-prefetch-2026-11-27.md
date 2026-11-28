# Weight prefetch and SIMD scale unpacking

Native Intel CPU runs used LFM3 1.7B Q4_K_M, llama.cpp b11960 and a warm mapped GGUF. Initial 192-token medians were 25.59, 25.40 and 25.59 tok/s on a Mars story, Linux page-cache explanation and LRU implementation. Four-thread screening kept low-locality prefetch lookahead of two rows and SIMD unpacking of Q4_K scales. The combined change improved the three workloads by 2.76%, 3.23% and 2.25% in screening. Wider arithmetic, local activation quantization, a two-level barrier and direct writes in isolation were dropped.

In the final comparison, the Mars story went from 31.45 to 32.36 tok/s, first-token time remained 0.49 seconds and peak RSS remained 1,124.95 MiB. Separate battery runs checked the change under reduced CPU power. The combined prefetch and scale unpacking were integrated.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-prefetch-cpu-2026-11-27.md
```
