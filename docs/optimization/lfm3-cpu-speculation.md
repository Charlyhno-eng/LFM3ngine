# Speculative decoding on CPU

The optional self-drafting benchmark skips selected feed-forward layers to propose tokens and checks them with the full model. It measures acceptance, drafting and verification separately. The experiment used a native Release build with llama.cpp b11960, four threads and LFM3 1.7B Q4_K_M. Three greedy 64-token runs per natural prompt gave these medians.

| Reply | Baseline | Width 2 | Width 4 | Accepted, width 2 | Accepted, width 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mars story | 24.16 | 18.57 | 12.32 | 29/63 | 39/141 |
| Linux page cache | 23.72 | 19.50 | 13.54 | 38/63 | 48/127 |
| LRU implementation | 24.42 | 21.97 | 16.92 | 53/63 | 71/108 |

Rates are in tok/s. Draft and verification costs outweighed accepted tokens. The application kept ordinary decoding. To reproduce the experiment, configure with `-DMINI_SPECULATIVE_BENCH=ON`, build the benchmark and compare ordinary runs against `--spec-width 2` and `--spec-width 4`; the default skip mask is `222222` in hexadecimal.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-speculation-cpu.md
```
