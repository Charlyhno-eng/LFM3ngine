# OpenSet LLM on Ternary Bonsaï 2.5 27B

## Model and engines

The test uses the local `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` file of 5,993,834,848
bytes. The LFM3ngine loader fails on `output.weight` with `invalid ggml type 143`.
This type corresponds to PrismML PTQ1_0 format. [Model sheet and GGUF formats](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)

The engines that accept the file are OpenSet `d47281c` with its ten patches, PrismML
`e3de715` without these fixes and the official CPU binary of PrismML
`prism-b12232-f702476`. The first two are compiled in Native Release, GCC 13.3, with the
same CMake options. The official binary is compiled with GCC 11.4 and selects its CPU
module at launch. Using the same revision lets us measure the effect of all
patches.
[OpenSet](https://github.com/opensetlabs/openset-llm/tree/d47281c2c63a0c95e807def18d93d6279da15aca)
· [Review PrismML pinned](https://github.com/PrismML-Eng/llama.cpp/tree/e3de715222b2667c54a267441159a5729f11155e)
· [Recent PrismML version](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12232-f702476)

## Benchmark setup

Intel Core i7-1195G7 on mains, 4 cores and 8 hardware threads, AVX-512 VNNI and VBMI, 15
GiB of RAM usable on Linux. Each local server runs alone, without GPU, with four threads
for reading the question and generation. It uses a context of 4,096 tokens with K/V F16
cache, Flash Attention and a single slot. The test decodes with temperature 0 in chat
mode without reasoning. The prefix cache between queries is disabled. A short heat
request per launch is excluded from the measurements.

The requests relate to the Linux page cache, the opening of a Martian story and a Python
function that retrieves an atomic SQLite task. The server receives 53, 64 and 60 tokens
respectively. The responses are capped at 64 tokens. The generation rate comes from the
`timings.predicted_per_second` field of the local API. The pre-filling rate comes from
`timings.prompt_per_second`. The total time is the HTTP duration after starting the
server. The maximum RSS comes from `VmHWM` and includes the resident map pages.

Common configuration, for each binary and GGUF without multitoken prediction head (MTP).

```sh
llama-server -m "$model" -ngl 0 -t 4 -tb 4 -c 4096 -b 2048 -ub 256 -np 1 \
  -ctk f16 -ctv f16 -fa on --cache-ram 0 --ctx-checkpoints 1 \
  --reasoning off --spec-type none --no-webui --no-warmup \
  --host 127.0.0.1 --port 18761
```

`POST /v1/chat/completions` requests use `temperature: 0`, `seed: 2026`, `max_tokens: 64`, `cache_prompt: false` and `chat_template_kwargs.enable_thinking: false`. For
OpenSet, `LLAMA_RESUME=0` disables state recovery from disk.

<details> <summary>Exact requests</summary>

- Explains to a beginner developer how the page cache works on Linux. Gives a concrete
  example that distinguishes available memory and free memory, then tell how to
  interpret the release of free -h.
- Write the beginning of a science fiction story in French. In a Martian station, a
  technician discovers that the weather forecasts have been written by hand. Build the
  scene with concrete details and a brief dialogue.
- Write a Python function using sqlite3 that claims the oldest tailed job from a jobs
  table with id, status, and created_at columns. Show how to make claiming atomic across
  workers, and explain what your function returns when no jobs are tailed.

</details>

## Standard decoding on the local GGUF

One engine pass on each of the three requests. The nine responses reach 64 tokens and
none of the timed queries reuse prefixes. All columns give medians.

| Engine | Decoding | Pre-filled | HTTP duration | max RSS | Ready after |
| --- | ---: | ---: | ---: | ---: | ---: |
| PrismML `e3de715` | 1.04 tok/s | 1.26 tok/s | 107.90 s | 6.29 GiB | 3.55 s |
| PrismML `f702476` | 2.30 tok/s | 2.93 tok/s | 47.91 s | 6.29 GiB | 1.86 s |
| OpenSet `d47281c` | 4.31 tok/s | 18.69 tok/s | 17.88 s | 6.61 GiB | 16.31 s |

The paired median throughput difference is **+313.8 %** compared to the same fork without
patches (+302.7 to +314.4 %) and **+87.7 %** compared to the recent PrismML version
(+83.3 to +88.1%). Compared to the recent version, pre-filling gains +542.1% in paired
and the HTTP duration decreases by 62.5%. The peak RSS increases by 336 MiB. OpenSet
reconditions weights at startup and retains 6.17 GiB of anonymous memory after response,
compared with 0.70 GiB for recent PrismML, which mainly keeps pages from the mapped
file.

The decoded text is identical byte for one request on three facing the starting fork and
for two out of three facing the recent binary. The protocol measures the throughput,
without quality evaluation.

| Request | PrismML `e3de715` (tok/s) | PrismML `f702476` (tok/s) | OpenSet (tok/s) | Variance against `f702476` |
| --- | ---: | ---: | ---: | ---: |
| Linux Page Cache | 1.04 | 2.29 | 4.19 | +83.3 % |
| Martian story | 1.04 | 2.30 | 4.31 | +87.7 % |
| SQLite Task Queue | 1.04 | 2.30 | 4.32 | +88.1 % |

## Multitoken prediction on the same basic model

The local GGUF does not contain an MTP head. The official GGUF
`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` was rebuilt under `/tmp` with the 851 tensors
of the local file and the 15 tensors from the official head. The base weights are identical
byte for byte. The SHA-256 of the set corresponds to the published file (`e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`).
[PrismML MTP variant](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf)

Both configurations use the same file. The first keeps the standard decoding. The second
applies the `serve` parameters of OpenSet, with `--spec-type draft-mtp`, three tokens
offered at each step and its proposal vocabulary of 65,536 tokens. The engine checks
proposals before accepting them. [OpenSet launch settings](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/serve)

Two reverse-order passes give six pairs of 64 tokens. Throughput rates per request are
medians, such as relative differences between matched requests.

| Request | MTP disabled | MTP enabled | Paired gain | Proposals accepted |
| --- | ---: | ---: | ---: | ---: |
| Linux Page Cache | 4.23 tok/s | 6.05 tok/s | +43.4 % | 35.9 % |
| Martian story | 4.25 tok/s | 4.99 tok/s | +17.5 % | 23.9 % |
| SQLite Task Queue | 4.29 tok/s | 9.47 tok/s | +120.7 % | 76.8 % |
| Together | 4.29 tok/s | 6.05 tok/s | +43.4 % | — |

The six pairs gain between +13.3 and +125.6 per cent. The median HTTP duration increases
from 18.10 to 13.43 s and the peak RSS from 6.61 to 7.37 GiB. Four of the six pairs
render the same text byte for byte. The two differences relate to the narrative. None of
the processes tested from swap pages to the survey performed after each response.

## Scope for LFM3ngine

OpenSet operates CPU kernels here that reorganize and decode PTQ1_0 ternary weights,
with an additional gain when the model provides an MTP head. LFM3 uses Q4_K and Q6_K
weights and its GGUF has no MTP head. Code changes in this trial remain in benchmark
build isolated under `/tmp`. [Core PTQ1_0 d](https://github.com/opensetlabs/openset-llm/blob/d47281c2c63a0c95e807def18d93d6279da15aca/kernels/ptq1-fast.inc)
· [Previous measures on LFM3](lfm3-openset-comparison-2026-11-29.md)
