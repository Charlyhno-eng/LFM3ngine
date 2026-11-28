# CPU projection scheduling and block unrolling

Native four-thread CPU benchmarks with LFM3 1.7B Q4_K_M used a warm GGUF and natural Mars story, page-cache explanation and LRU code replies. Three initial runs per prompt yielded medians of 23.95, 23.96 and 23.71 tok/s. The best schedule redistributes the last eighth of projection output rows among workers. The Q4_K and Q6_K inner loops were also unrolled four ways. Half-row redistribution, restricting the redistribution to vocabulary projection and unrolling by two were dropped.

The integrated build reached 26.05, 26.09 and 26.09 tok/s versus 24.52, 24.51 and 24.48 in the paired baseline. First-token medians changed by at most 0.01 seconds and peak RSS stayed around 1,124 MiB. Both changes were kept. Experimental convolutions either changed generated text or depended on contraction choices. The acquire/release barrier provided no consistent gain.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-projections-cpu-2026-11-27.md
```
