# Decode throughput across long replies

The grouped F16 kernel assigns a K/V head to each worker and processes its query heads together. The reference was `6c6f747` using the same per-interval reporting. Both native Release builds used LFM3 1.7B Q4_K_M, GCC 13.3, llama.cpp b11960, four threads and seed 2026 on a mains-powered i7-1195G7. The GGUF was warm, runs were sequential and `--report-every 128` measured sustained throughput.

| Reply | Tokens | First measured interval | Final measured interval | Whole reply |
| --- | ---: | ---: | ---: | ---: |
| Science-fiction story | 1,025 | 26.32 → 27.10 | 25.67 → 26.65 | 25.94 → 26.94 tok/s |
| SQLite and asyncio chapter | 1,025 | 27.09 → 27.14 | 26.28 → 26.28 | 26.40 → 26.86 tok/s |
| Architecture report | 513 | 26.03 → 26.66 | 25.54 → 26.41 | 25.80 → 26.59 tok/s |

The grouped F16 kernel was kept. It retains the reference rounding order in the score and value accumulation.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-debit-reponses-longues-2026-11-27.md
```
