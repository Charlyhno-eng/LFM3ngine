# CPU decode throughput and November architecture experiments

Tested LFM3 1.7B Q4_K_M and llama.cpp b11960 with four unpinned CPU threads. The reference was `39af67e`. Three alternating 192-token runs used seed 2026 and a 4,096-token context. GFNI-assisted Q4_K and Q6_K unpacking was kept after median results improved from 26.31 to 26.49 tok/s for the Mars story, 27.19 to 27.30 for the Linux page cache and 27.10 to 27.23 for LRU code. Sustained replies of 1,025 and 769 tokens went from 26.79 to 27.08 and 27.06 to 27.16 tok/s respectively.

At 8,192 context tokens with 257 generated tokens, the tiled Q8_0 experiment returned 23.94–23.93 tok/s versus 24.04–23.97 on a 7,189-token French document. On a 7,568-token English document it returned 23.80 versus 23.66. The experimental variant was dropped. A lossless weight compression study estimated limited bandwidth savings before decompression and layout costs. It remained exploratory.

The earlier i7 probe measured approximately 50 ms to verify two positions and 82 ms to verify four. At an extra 5 ms per pass for draft and state restoration, 35 tok/s would need 1.93 or 3.05 emitted tokens per pass respectively. [Block verification](reference-cpu-2026-11-27.md#block-verification) · [Wavefront](https://arxiv.org/abs/2611.31638)

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-debit-cpu-2026-11-28.md
```
