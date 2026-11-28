# CPU optimizations inspired by OpenSet LLM

Benchmarked LFM3 1.7B Q4_K_M with four threads on the i7-1195G7 against `d6da55b`. Weight prefetch and CPU repacking gave mixed results around the 22–23 tok/s baseline on the Mars story, page-cache explanation and LRU implementation. Computing Q4_K rows in pairs decreased throughput by 0.38–4.58%. Fusing FFN projections and SwiGLU improved the three short tests by 1.18–2.18% in the initial screening but was left out of the integrated build.

The grouped Q8_0 prototype reused K/V rows across query heads. It improved throughput from 19.99 to 20.55 tok/s on a 3,981-token French synthesis and from 18.73 to 19.27 on a 3,765-token English review. In the integrated build these pairs measured 18.08 → 18.83 and 17.93 → 18.72 tok/s respectively, at effectively unchanged peak RSS and first-token latency. Grouped Q8_0 attention was kept for the supported long-context path.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-openset-cpu-2026-11-27.md
```
