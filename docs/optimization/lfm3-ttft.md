# LFM3 time to first token

LFM3's empty reasoning block now runs as part of prompt prefill. The first
token uses the logits from the final prefill batch. On a follow-up, the
engine reuses the decoded attention and convolution state for visible
replies. It batches any pending reply tokens and the turn
delimiter with the new question. When generation includes reasoning, the
engine restores the prefill state and replays the visible reply on the next
turn.

## Benchmark

The reference was `22c2899`. Both builds used LFM3 1.7B Q4_K_M, Release,
GCC 13.3.0, native CPU instructions and llama.cpp b11960. The i7-1195G7
used four inference threads on Linux 6.8 with the `powersave` governor.
The model file was warm in the page cache. Each workload used three
alternating pairs with a 4,096-token context and a 72-token generation
limit per turn. The Mars story and follow-up used greedy sampling. The
French explanation used seed 2026.

First-token time starts when the engine receives a question with the model
open. Decode throughput covers the interval between the first and last
sampled tokens.

| Workload | Median first token, before → after | Decode tok/s, before median (range) | Decode tok/s, after median (range) |
| --- | ---: | ---: | ---: |
| Mars story | 0.90 → 0.81 s | 12.98 (12.83–13.02) | 12.97 (12.75–13.04) |
| Linux page cache explanation in French | 0.94 → 0.88 s | 12.93 (12.74–12.97) | 12.90 (12.75–13.31) |
| Mars cabin story opening | 0.83 → 0.82 s | 12.82 (12.71–13.16) | 13.18 (13.03–13.19) |
| Mars cabin story follow-up | 0.95 → 0.27 s | 12.90 (12.68–13.27) | 12.92 (12.35–13.21) |

The story outputs differed between builds and remained reproducible within
each build. The French explanation matched across all pairs. Median peak
RSS stayed within 0.2 MiB of the reference for each workload. Keep the
prompt batching and reuse of decoded reply tokens.

A one-pair screening run on the Mars story used 16 generated tokens. A
128-token prompt batch reduced first-token time from 0.81 to 0.68 s and
increased peak RSS by 7.5 MiB. Decode reached 13.11 tok/s compared with
13.17 tok/s. Keep the 64-token batch to preserve the smaller workspace.

The GTK and terminal builds both generated replies. The engine check also
covered stopping after 12 tokens, following up in the same chat, resetting,
and rolling over a 128-token context. On Xephyr, the X11 welcome process
loaded GTK and the engine module when the model was opened.

## Reproduction

Save the reference benchmark executable before rebuilding. The default
prompt is the Mars story. For the French explanation use `--seed 2026` and
`--prompt "Explique en cinq paragraphes détaillés comment le cache de pages du noyau Linux accélère la lecture de fichiers, puis illustre le comportement sous pression mémoire."`.

```sh
cmake --build build-cli-verified --target mini-inference-bench --parallel 4
python tools/bench_decode.py build-cli-verified/mini-inference-bench \
  --reference "$reference" --model "$model" --context 4096 \
  --runs 3 --tokens 72 --allow-output-differences
```

The follow-up measurement used `mini_generate` twice on one engine opened
with `context = 4096`, `max_tokens = 72` and `greedy = true`. The prompts were
“Write the opening of a science-fiction story about a geologist who finds an
empty cabin on Mars.” and “Continue the story with dialogue and explain what
the geologist found.”
