# CPU kernels and selective output-projection reads

The native GCC Release reference used llama.cpp b11960, LFM3 1.7B Q4_K_M and four threads. Three 192-token runs per prompt gave medians of 25.36 tok/s for the Mars story, 24.37 for the Linux page-cache explanation and 25.99 for LRU code. First-token medians were 0.54–0.59 seconds. Short VNNI, native F16 conversion and thread-count trials varied across prompts and passes. None of the tested variants from this round was integrated.

For top-50 sampling, two prototypes used upper bounds to avoid reading part of selected Q6_K vocabulary rows. The one-block suffix bound stored 0.49 MiB of norms, with a theoretical maximum of 26.9 MB less weight traffic per token. In three alternating 144-token pairs per prompt, the story went from 22.31 to 22.72 tok/s and LRU code from 22.42 to 22.40 tok/s. Median paired changes were +2.11% and −1.97%, respectively. The two-threshold version gave −0.31% and −3.72% in two pairs per prompt. Both prototypes matched the reference text and raised first-token latency and peak RSS. Neither was kept.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-cpu-vnni-et-projection-2026-11-27.md
```
