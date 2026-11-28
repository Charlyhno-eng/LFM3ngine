# CPU feed-forward reads, page sizes and long context

Native GCC 13.3 and llama.cpp b11960 benchmarks used the LFM3 1.7B Q4_K_M model without speculation. The Mars story, Linux page-cache explanation and LRU implementation started at 21.86, 21.04 and 21.77 tok/s. Pairing the gate and up projections yielded paired changes of −4.50%, −0.57% and +1.54% respectively. It was dropped.

Moving model weights from the mapped GGUF to 2 MiB pages reduced mean decode time from 43.01 to 42.16 ms per token, while peak RSS rose from 1,125 to 2,171 MiB. The 4 KiB anonymous copy also used 2,171 MiB and took 43.92 ms per token. The mapped file was kept.

An activation probe found about 7.6% exact zeros in Q8_K, fewer than 0.8% exact-zero contiguous pairs, and no zero groups of 32. Dropping half the smallest SwiGLU components introduced roughly 12% L2 error. Deciding from the gate alone increased that to 27–29%. These results ruled out the tested selective FFN reads. Long-context Q8_0 testing continued separately. [Attention-cache results](lfm3-attention-cache-2026-11-27.md)

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-cpu-ffn-et-trafic-memoire-2026-11-27.md
```
