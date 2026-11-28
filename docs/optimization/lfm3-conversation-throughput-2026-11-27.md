# Decode throughput over several conversation turns

The four-thread benchmark used a warm LFM3 1.7B Q4_K_M, native GCC 13.3 Release, llama.cpp b11960, Linux 6.8 and a mains-powered i7-1195G7. Commit `033caca` was the reference. The same context was reused across four natural turns about district heating and a SQLite task queue.

| Conversation | Reference turns, tok/s | Updated turns, tok/s |
| --- | --- | --- |
| District heating | 26.05, 25.41, 25.98, 25.13 | 27.07, 26.41, 26.09, 25.66 |
| SQLite task queue | 27.01, 26.53, 26.06, 25.54 | 26.83, 26.54, 26.09, 25.68 |

Matching the K/V traversal to the grouped query heads kept generated text identical and improved final-turn throughput slightly. On the long-document follow-up, aligned tiled F16 went from 25.22 to 25.39 tok/s with peak RSS at about 1,191 MiB. The F32 accumulators and Q8_0 variants changed output on that workload. The grouped F16 path was kept.

Pass each question with a separate `--prompt` in the same benchmark invocation. Use `--report-every 128` to measure throughput over successive parts of each reply.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-debit-conversation-2026-11-27.md
```
