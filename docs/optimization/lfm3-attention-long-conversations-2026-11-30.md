# LFM3 attention throughput in long conversations

At each generated token, the attention layers consult the keys and values of the
previous positions. The work increases with the amount of history used. The measurements
below relate to this decoding rate, calculated from the second token of each response.
The delay at the first token includes the preparation of the turn.

## Conditions

LFM3 1.7B Q4_K_M, GCC 13.3.0 in Native Release and llama.cpp b11960, four threads on a
Core i7-1195G7 on Linux 6.8, on sector. The reference is `f1d9567` with the local
modification of the already present sampler, shared by all variants. Benchmarks use the
chat sampler and cache model file. RSS is the peak reported by GNU time.

## Measurement of the decrease

The SQLite scenario reaches 448 tokens per turn and maintains the context over all eight turns. Reference measurements, in tokens/s, are 32.11, 31.68, 31.04, 31.29, 30.59,
30.43, 30.54 and 29.81. The throughput of the last turn is 7.2% lower than that of the
first turn. The first token of the last turn arrives in 0.39 seconds. Part of the
exploratory tests coincided with local compilations.

## Document-based tests

The first messages contain 3,172, 6,869 or 14,834 tokens of documents. The second
message asks for a validation plan based on the response. The two passages at 8,192
tokens use different seeds and generation limits to vary responses. The table compares
each build with the reference of its own passage.

| Cache and budget | Variant | First turn throughput, tok/s | Follow-up throughput, tok/s | Peak RSS, baseline → variant (MiB) |
| --- | --- | ---: | ---: | ---: |
| F16 · 4,096 | Scores by pairs and accumulation by four vectors | 29.17 → 25.71 | 25.79 → 27.09 | 1,292 → 1,292 |
| Q8_0 · 8,192 | Accumulation of values by groups of positions | 28.85 → 27.67 | 28.91 → 27.41 | 1,310 → 1,309 |
| Q8_0 · 16,384 | Accumulation of values by groups of positions | 23.51 → 18.86 | 20.77 → 22.36 | 1,418 → 1,418 |
| Q8_0 · 8,192 | Grouped accumulation and one K/V head per thread | 27.13 → 27.96 | 28.05 → 28.22 | 1,310 → 1,310 |
| Q8_0 · 8,192 | Previous variant with a pass dedicated to scores | 27.13 → 28.01 | 28.05 → 25.76 | 1,310 → 1,310 |

The responses compared are identical byte for byte. F16 and Q8_0 to 8,192 of 192 tokens
use seed 711. The first test at 8,192 and that at 16,384 use seed 2026 and 128 tokens
per response.

## Isolated measures and final choice

The first prototype F16 modifies both the calculation of scores and the accumulation of
values. With the 3,172 tokens document followed by five questions at 96 tokens per
response and the workers fixed on four physical cores, two passages in each order give a
median of 27.66 tok/s for the reference and 26.93 tok/s for this prototype.

An instrumented build executes the four combinations on the same tensors, turning their
order at each call. The measure adds the CPU time of each worker in the kernel for a
context of attention of at least 3,072 positions. Of 8,360 calls per variant, the
reference takes 198.5 μs per call, the scores per pair take 210.7 μs and the combination
takes 195.1 μs. The accumulation alone takes 185.7 μs (−6.4%). It treats four vectors
per head at a time and reuses each broadcast weight across four vectors. This change is
retained. The calculation of the scores per pair is ruled out.

A validation pair at 4,096 tokens, with the only change selected and the document of
3,172 tokens, gives 27.76 → 28.10 tok/s in the first turn (+1.2%) and 27.56 → 27.75
tok/s in follow-up (+0.7%). The two 192 tokens responses are identical byte for byte,
with seed 711. The delay at the first token of follow-up is 0.37 s in both constructs.
The peak RSS is 1,292 MiB in the two constructs and the total duration falls from 28.63 to 28.21 s. The overall throughput difference remains small compared to the variations
observed between passages. The 20 direct comparisons of the F16 kernel give the same bit
results for bits with absent, partial and complete masks. The chat with redirected input handled a question, its follow-up and a new question after `/new` at 4,096 and 8,192
tokens.

The same instrumentation on 8,360 Q8_0 calls gives 296.4 μs for reference, 281.8 μs for
cluster accumulation, 300.9 μs for head distribution K/V and 278.6 μs with an additional
pass for scores. Q8_0 variants are ruled out as the gains measured in the core or on a
turn do not repeat consistently at the response scale.

## Reproduction

Compile the benchmark in Release and explicitly pass the template. The conversation
essay reuses the same context for the eight rounds.

```sh
cmake --build build --target LFM3ngine-bench -j 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
/usr/bin/time -f 'RSS %M KiB | wall %e s' ./build/LFM3ngine-bench \
  --model "$model" -t 4 -c 4096 -s 2026 -n 448 --report-every 128 \
  -p 'Explain how a SQLite-backed task queue can survive crashes. Discuss transaction boundaries, leases and idempotency in depth, with concrete examples.' \
  -p 'Develop the schema and SQL transaction for claiming jobs in that queue. Walk through concurrent workers and failure cases in depth.' \
  -p 'Write a Python worker for the same queue, including retries and graceful shutdown. Explain the reasoning behind the design in detail.' \
  -p 'How would you instrument the worker and the queue? Develop a practical observability plan and walk through an incident in detail.' \
  -p 'Design the recovery procedure for expired leases and jobs with ambiguous external side effects. Use concrete examples from our design.' \
  -p 'Review how the system behaves when it reaches heavy load. Discuss WAL checkpoints, contention, backpressure and what we should measure.' \
  -p 'Write an integration test plan for the design, with examples that reproduce failures at the transaction boundaries.' \
  -p 'Prepare an operational runbook for the system we have designed. Explain how to diagnose and recover from several realistic incidents.'
```

The document-based tests reuse the long prompts from the November 30 CPU campaign. [CPU throughput campaign](lfm3-throughput-campaign-2026-11-30.md#attention-with-a-long-history)
The F16 case takes the first 12,000 characters of the prompt at 8,192 tokens and truncates at the last newline. Add a second `-p` to the same invocation with the question
below.

> Expand on one of the trade-offs from your answer and develop a concrete validation
plan based on the reports.

The raw measurements and scripts of this session are in `/tmp/mini-long-chat.qdYGsd`.
