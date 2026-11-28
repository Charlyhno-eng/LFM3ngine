# VNNI integer accumulation for CPU projections

Kept 512-bit VNNI integer accumulation for both Q4_K and Q6_K. Native Release measurements compared the direct projection baseline with the integrated kernel using LFM3 1.7B Q4_K_M, short and long context, and natural prompts. The three 144-token prompts about a beekeeper, write-ahead logs and a Rust task queue used five alternating pairs with seed 2026. Medians changed from 26.41 to 26.95, 26.66 to 27.00 and 26.66 to 27.00 tok/s. First-token latency stayed within 0.01 seconds and RSS was about 1,125 MiB. The Mars, page-cache and LRU follow-up also improved by 0.94–1.66%.

A further tiled attention experiment at 8,192 context tokens changed VNNI-only rates of 25.94 and 26.02 tok/s to 25.98 and 25.88 on French and English documents. The attention variant stayed experimental. A projection probe matched the AVX2 path bit for bit on 67,968 results. Haswell, Skylake-AVX512 and Ice Lake builds passed. Native object code used ZMM `VPDPWSSD` instructions.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-vnni-accumulation-2026-11-27.md
```
