# CPU attention cache at short and long contexts

Native GCC 13.3 Release builds used llama.cpp b11960, LFM3 1.7B Q4_K_M, four threads and seed 2026. Tested French and English page-cache explanations, Mars stories and long-document tasks. On short questions, the tiled Q8_0 path produced mixed results around 22–23 tok/s. Profiles put attention at 0.55 ms of 44.78 ms per token on the short English explanation, versus 19.36 ms of 63.33 ms on a document of about 6,200 tokens.

The integrated Q8_0 cache uses tiled prefill, AVX-512 value accumulation and split-KV decode. The final test used an 8,192-token context and 96 generated tokens per document. Each document used one pair and the order reversed between documents.

| Document | F16 → Q8_0 | First token | Peak RSS |
| --- | ---: | ---: | ---: |
| French synthesis | 16.03 → 19.57 tok/s | 35.42 → 34.70 s | 1,260 → 1,196 MiB |
| English engineering review | 16.05 → 20.28 tok/s | 35.30 → 33.88 s | 1,260 → 1,196 MiB |

Q8_0 matched the prototype output. Two short-context pairs per prompt matched the F16 reference, with median throughput changes of −0.7% to +2.6% and first-token differences at most 0.02 seconds. The build kept F16 at 4,096 context tokens and Q8_0 in supported long-context configurations. Tests covered fallback to F16 if Q8_0 initialization failed, cancellation, context reuse and reset.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-cache-attention-fr-en-2026-11-27.md
```
