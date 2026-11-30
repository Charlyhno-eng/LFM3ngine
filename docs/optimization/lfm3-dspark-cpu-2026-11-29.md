# DSpark speculative decoding for LFM3 on CPU

The DSpark community drafter for LFM3 offers several tokens. llama.cpp checks these tokens
with the main model, according to the same general principle as Bonsaï's MTP decoding.
The draft has four layers of attention and a proposal vocabulary of 32,000 tokens. The
Q4_K_M weights of the main model remain the same. [DSpark model](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark-GGUF/tree/8eb1b8ae46f7186c76cdaf861feff39ab150163d)
· [DSpark support in llama.cpp](https://github.com/ggml-org/llama.cpp/pull/25173)

## Benchmark setup

Intel Core i7-1195G7, four CPU threads, context of 4,096 tokens, caches K/V F16 and one
active conversation at a time. LFM3ngine uses the Release binary of OpenSet study,
based on `cfd80f8`. The experimental server comes from llama.cpp `074f1f3f`, compiled
with GCC 13.3 as native release. Server variants share this binary and the same
parameters. The Q4_0 and Q4_K_M drafts are quantized locally from the F16 draft, with
`llama-quantize`. [Revision llama.cpp](https://github.com/ggml-org/llama.cpp/tree/074f1f3f730c1d17f34645d62c1859c74bedbdd8)

A response of 64 tokens for each on each of the three first-turn prompts from [Kinetic study](kinetic-cpu-comparison-2026-11-29.md#prompts), Martian narrative in English,
Linux explanation in French and Python code for a SQLite task queue. The benchmark uses the
most likely token selection to compare the generated identifiers. The server is
preheated by a separate short response and the prefix cache is disabled on the measured
queries. The throughput counts the intervals between the first and last token. The server RSS
is the peak of the process during all queries.

The paired gain is the median of the three deviations per question against the same server with DSpark disabled. LFM3ngine throughput measures the current chat on the same
set. The measurements cover short dialogue and only one sampling setting. The
announcement of the draft up to 3.1× comes from a vLLM bench on a GPU with a different format for the main model. [Original drafter results](https://huggingface.co/LiquidAI/LFM3-1.7B/discussions/29)

## Results

| Configuration | Story, tok/s | Linux, tok/s | SQLite, tok/s | Median, tok/s | Paired difference | RSS, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current LFM3ngine | 25.32 | 25.60 | 25.62 | 25.60 | — | 1,122 |
| llama.cpp, without draft | 23.33 | 24.42 | 23.65 | 23.65 | — | 1,891 |
| DSpark Q8_0, width 2 | 19.67 | 17.30 | 21.33 | 19.67 | −15.67 % | 2,328 |
| DSpark Q4_0, width 2 | 20.10 | 18.21 | 22.16 | 20.10 | −13.84 % | 2,303 |
| DSpark Q4_K_M, width 4 | 17.74 | 16.79 | 21.80 | 17.74 | −23.97 % | 2,306 |

- DSpark Q8_0, width 2 accepts 72 tokens out of 229, reproduces 3/3 token sequences and
  gives a paired difference of -22.31% against LFM3ngine.
- DSpark Q4_0, width 2 accepts 74 tokens out of 228, reproduces 3/3 token sequences and
  gives a paired difference of -20.62% against LFM3ngine.
- DSpark Q4_K_M, width 4 accepts 78 tokens on 425, reproduces 2/3 token sequences and
  gives a paired difference of -29.96 per cent against LFM3ngine.

The DSpark variants were discarded after this series. The main model reads about 1.1 GB
of weight. The draft adds its its own weight reads, and verification has to process the proposals.
On these answers, the time saved by the accepted tokens remains less than this cost.

## Reproduction

Compile `llama-server` to the above revision with `-DGGML_NATIVE=ON` and
`-DGGML_OPENMP=OFF`, then run it on a local socket. For control, omit arguments from
`-md`.

```sh
llama-server -m "$model" -ngl 0 -t 4 -tb 4 --poll 0 -c 4096 -b 512 -ub 512 \
  -fa on -np 1 --host /tmp/lfm3-bench.sock --no-warmup --cache-ram 0 \
  --no-ui --fit off -md "$draft" -ngld 0 -td 4 --spec-type draft-dspark \
  --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0
```

Send to `/completion` the ChatML formatted question with the system message of LFM3ngine and the `<think></think>` suffix. Use `temperature: 0`, `seed: 2026`,
`n_predict: 64`, `stream: true`, `return_tokens: true` and `cache_prompt: false`. The
last event contains the number of proposed and accepted tokens. To measure LFM3ngine, use
`LFM3ngine-bench --model "$model" -g -t 4 -c 4096 -s 2026 -n 64 -p "$question"`.
