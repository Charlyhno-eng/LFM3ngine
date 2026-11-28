# LFM3 CPU allocation and RAM

Automatic thread selection now takes the minimum of the process affinity, the Linux cgroup v2 CPU quotas in its hierarchy, and the four-thread default cap. Quotas round down with a one-thread minimum. The explicit benchmark override still takes precedence. BPE merge strings moved to contiguous storage and rank lookup uses views into it. On model close, glibc returns free heap pages.

The reference was `a47a530`. Both native Release builds used GCC 13.3, glibc 2.39, llama.cpp b11960 and a warm LFM3 1.7B Q4_K_M on a mains-powered i7-1195G7. Runs alternated with seed 2026, 4,096 context tokens and automatic threads. With no CPU quota, harmonic mean throughput on the Mars story, Linux cache explanation and SQLite task queue was 26.96 → 26.92 tok/s. At a 200% quota, the same mean was 9.16 → 23.03 tok/s and CPU time dropped from roughly 30–33 seconds to roughly 12 seconds. Total RSS after generation was 1,125.7 → 1,119.2 MiB, and after close it was 70.7 → 11.1 MiB.

The tokenizer matched the original byte for byte across all serialized merges and 1,023 multilingual lines. Tests covered explicit threads, affinity and parent quotas, as well as stopping generation, reset and reopen. The thread selection, compact BPE storage and heap trim were kept. Disabling model preloading and changing the 64-token preparation batch were dropped after measuring first-token delays or divergent text.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-allocation-cpu-ram-2026-11-28.md
```
