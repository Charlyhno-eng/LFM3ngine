# CPU decoding trials inspired by Cerebras and Together AI

Cerebras's layer-dropout study measures early exit and intermediate block skipping in models trained at variable depth. Its dense controls lose accuracy rapidly when blocks are skipped. The local trial drops whole residual blocks from the existing LFM3 GGUF and uses the same smaller graph as a self-draft. The Cerebras and Neural Magic sparse Llama study uses separately pruned and retrained weights and a sparse runtime. [Don't Drop Dropout](https://arxiv.org/abs/2609.05275) · [Enabling High-Sparsity Foundational Llama Models](https://openreview.net/pdf?id=MuRhZtBw0N)

Together AI's Sequoia measures verification cost by batch width to choose a budget for the hardware. This trial applies that principle to linear drafts of one to three proposals, with a fixed maximum and a variant that ends the draft at low confidence. It retains LFM3's chat sampler at every verified position and restores the convolution state at a rejection. SpecExec and Sequoia also explore branching drafts. Medusa trains multiple output heads, and TriForce uses a highly reduced retrieval cache for long-context drafting. [Sequoia](https://arxiv.org/abs/2402.12374) · [SpecExec](https://arxiv.org/abs/2406.02532) · [Medusa](https://proceedings.mlr.press/v235/cai24b.html) · [TriForce](https://arxiv.org/abs/2404.11912)

## Benchmark setup

The production reference was revision `d996790`, built with GCC 13.3 in native Release with llama.cpp b11960. All trials used the same LFM3 1.7B Q4_K_M GGUF, already resident in Linux's page cache. Each process ran on an Intel Core i7-1195G7 under Linux 6.8.0-147 on AC power with four workers pinned to cores 0–3, the `balance_performance` energy preference and a context budget of 32,000 tokens. One conversation ran at a time. The three short prompts covered explanation, story and code, using the default chat sampler and seed 2026. A run generated up to 112 tokens. Decode rate counts the token intervals after the first token. For each prompt, the reference is the mean of the production runs before and after the variants. The reported percent change is the median of the three per-prompt changes.

The static tests bypass layer 23, layers 14, 18 and 22, or layers 18 to 23, with layers numbered from zero. The speculative tests use the three interleaved layers by default, or an exit after layer 17. A width of two verifies the previously emitted token and one proposal. A width of four can verify three proposals. The adaptive variant stops proposing after a draft top-two logit margin below 2.0. The optional batched output projection shares unpacked 2-bit weights across two to four output positions and uses the current 512 candidates per worker for Q6_K rescoring at each position. The standard verifier uses the backend's full batched Q6_K output projection.

## Free generation

The production and instrumented controls emitted the same text on all three prompts. The production controls before and after each series also matched. All runs reached the 112-token cap.

| Generation variant | Linux, tok/s | Story, tok/s | SQLite, tok/s | Median, tok/s | Paired change (range) | Identical text | Accepted proposals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Production reference | 29.98 | 30.90 | 29.70 | 29.98 | 0% | — | — |
| Instrumented control | 29.82 | 30.79 | 30.18 | 30.18 | −0.36% (−0.52% to +1.60%) | 3/3 | — |
| Skip the final layer | 30.82 | 31.61 | 31.23 | 31.23 | +2.82% (+2.30% to +5.13%) | 0/3 | — |
| Skip three interleaved layers | 32.04 | 34.12 | 34.44 | 34.12 | +10.42% (+6.89% to +15.94%) | 0/3 | — |
| Exit six layers early | 37.07 | 38.43 | 38.78 | 38.43 | +24.37% (+23.67% to +30.55%) | 0/3 | — |
| Speculation, width 2 | 19.30 | 20.12 | 20.09 | 20.09 | −34.89% (−35.61% to −32.37%) | 3/3 | 51/165 |
| Speculation, width 4 | 12.90 | 12.64 | 13.46 | 12.90 | −56.96% (−59.09% to −54.69%) | 3/3 | 76/391 |
| Speculation, adaptive width 2–4 | 19.17 | 19.44 | 18.66 | 19.17 | −37.09% (−37.18% to −36.05%) | 3/3 | 72/200 |
| Speculation, width 2 with early-exit draft | 19.05 | 20.12 | 19.97 | 19.97 | −34.89% (−36.45% to −32.77%) | 3/3 | 26/165 |
| Speculation, width 2 with shared 2-bit projection | 20.83 | 20.96 | 21.09 | 20.96 | −30.51% (−32.17% to −29.00%) | 3/3 | 51/165 |
| Speculation, width 4 with shared 2-bit projection | 13.32 | 13.19 | 14.00 | 13.32 | −55.56% (−57.31% to −52.87%) | 3/3 | 76/391 |
| Speculation, adaptive width 2–4 with shared 2-bit projection | 20.16 | 20.24 | 19.50 | 20.16 | −34.35% (−34.50% to −32.74%) | 3/3 | 72/200 |
| Speculation, width 2 with early-exit draft and shared 2-bit projection | 20.39 | 20.96 | 20.68 | 20.68 | −31.98% (−32.17% to −30.38%) | 3/3 | 26/165 |

All eight speculative variants reproduced the three reference answers byte for byte. They increased median peak RSS from approximately 1,203 MiB to 1,206–1,212 MiB. The best decode rate was 20.96 tok/s. At that width, a draft proposal took a median 30.07 ms and a two-position verification took 42.81 ms. Even with perfect acceptance, those two measured costs alone imply around 27.4 tok/s. Stopping the draft six layers early lowered the cost per proposal to 26.83 ms with the same output kernel, and accepted only 26 of 165 proposals.

## Verification and output checks

The verification probe replayed the first 80 tokens of each greedy reference answer in batches. The desired tokens were supplied from the reference trace. The measurement includes the target's sampling work and assumes free, perfect draft proposals. The percentage is paired against the single-token greedy pass for each prompt.

| Verification with known tokens | Median, tok/s | Median paired change | Median time per full batch |
| --- | ---: | ---: | ---: |
| Greedy reference, width 1 | 29.73 | 0% | — |
| Width 2, standard projection | 41.46 | +39.46% | 47.55 ms |
| Width 2, shared 2-bit projection | 44.96 | +50.77% | 43.79 ms |
| Width 4, standard projection | 51.14 | +72.12% | 77.18 ms |
| Width 4, shared 2-bit projection | 55.01 | +85.03% | 71.50 ms |

For the static variants, each model also consumed the same reference prefixes one token at a time. Agreement measures whether its highest-scoring token matched the next token chosen by the greedy reference. Each static variant changed all three free answers. The six-layer exit produced repetitive or incoherent text despite the higher decode rate.

| Static variant | Linux | Story | SQLite | Total greedy agreement |
| --- | ---: | ---: | ---: | ---: |
| Instrumented control | 80/80 | 80/80 | 80/80 | 240/240 (100.0%) |
| Skip the final layer | 59/80 | 50/80 | 66/80 | 175/240 (72.9%) |
| Skip three interleaved layers | 33/80 | 28/80 | 35/80 | 96/240 (40.0%) |
| Exit six layers early | 13/80 | 8/80 | 16/80 | 37/240 (15.4%) |

## Single-layer calibration and holdout

The calibration scanned all 24 layers individually on the first 48 greedy tokens of the Linux explanation. Layer 7 gave the highest agreement, which made it the candidate for free-generation and greedy-prefix checks on three different prompts.

| Bypassed layer | Agreement | Bypassed layer | Agreement |
| ---: | ---: | ---: | ---: |
| 0 | 1/48 | 12 | 38/48 |
| 1 | 31/48 | 13 | 40/48 |
| 2 | 26/48 | 14 | 29/48 |
| 3 | 37/48 | 15 | 38/48 |
| 4 | 33/48 | 16 | 39/48 |
| 5 | 40/48 | 17 | 40/48 |
| 6 | 37/48 | 18 | 39/48 |
| 7 | 42/48 | 19 | 36/48 |
| 8 | 36/48 | 20 | 38/48 |
| 9 | 40/48 | 21 | 34/48 |
| 10 | 39/48 | 22 | 35/48 |
| 11 | 39/48 | 23 | 39/48 |

The holdout used the chat sampler, with seed 711 for the heat pump explanation and the C11 code, and seed 17 for the railway story. Runs used the 112-token cap. The separate greedy-prefix check replayed 80 tokens per prompt.

| Holdout prompt | Reference, tok/s | Layer 7 bypassed, tok/s | Change | Greedy agreement |
| --- | ---: | ---: | ---: | ---: |
| Heat pump | 30.45 | 31.18 | +2.41% | 67/80 |
| Railway story | 30.38 | 31.80 | +4.69% | 63/80 |
| C11 circular buffer | 30.91 | 32.03 | +3.62% | 66/80 |

Bypassing layer 7 gained +3.62% on the holdout while changing all three free answers and matching 196/240 (81.7%) of the greedy reference decisions on identical prefixes.

The layer-skipping and speculative prototypes were discarded. The static variants changed the model's predictions, and every speculative configuration reduced the measured single-conversation decode rate.

## Full-history CPU decode follow-up

The follow-up kept every model layer and the entire history. It tested the grouped Q8_0 attention kernel used by the terminal and `LFM3ngine-bench` on the same GGUF, CPU and build as above. The first comparison reused the three natural prompts with seeds 2026, 711 and 17. Two longer conversations started with 25,500 and 51,000 characters of project reports, followed by two natural follow-up prompts. Each turn generated up to 128 tokens. One follow-up asked for the inventory code `AUBE-47-MICA`, threshold `68.4 °C` and audit date `2026-11-28` from the beginning of the history.

The fast single-precision softmax used GGML's vector exponential polynomial across four heads. It gave a median paired change of −1.47% over three short turns and +1.82% over six long turns. Its text changed in each short answer and both long conversations. The F16 control at a 4,096-token context matched byte for byte and varied by +0.60%. The single-precision prototype was removed.

The next screening pass compared query reuse across splits, trimming the trailing `-infinity` mask and writing empty partials directly, and combining both changes. A fourth prototype used double-precision range reduction and a polynomial with scalar `expf` fallback near the rounding midpoint. The comparison rotated each binary through the run order. It included three short prompts and three turns starting with 1,700 or 2,300 characters of project reports. The numbers below are medians of the matched percentage changes in decode speed. All variants reproduced the reference text in all six turns.

| Screening variant | Short turns | Turns with reports | Decision |
| --- | ---: | ---: | --- |
| Skip trailing masked positions | +1.64% | −0.33% | Discarded |
| Reuse quantized queries across splits | +1.30% | −1.65% | Discarded |
| Reuse queries and skip trailing masked positions | +1.23% | −0.46% | Discarded |
| Vector softmax with midpoint check in floating point | +1.38% | −0.59% | Discarded |

A second pass used another SQLite answer, a two-turn code-review request with 1,700 characters of reports, and a two-turn audit request with 19,000 characters of reports. The fast-mask variant also bypassed F16 conversion for zero mask entries. The bitwise midpoint check inspected the low 29 bits of the double significand to detect values within 1/128 ULP of the float rounding boundary and used a ninth-degree polynomial after range reduction. Both double-precision variants matched the system `expf` on all 195,035,137 float inputs between −80 and −2⁻¹⁷, inclusive, on glibc 2.39. The scalar path handled exceptional arguments. [glibc expf error bound](https://github.com/bminor/glibc/blob/release/2.39/master/sysdeps/ieee754/flt-32/e_expf.c)

| Second-pass variant | Short code | Two review turns | Two audit turns | Identical text |
| --- | ---: | ---: | ---: | ---: |
| Skip masked positions and bypass conversion of zero mask entries | +3.59% | −0.93% | +0.29% | 5/5 |
| Vector softmax with midpoint check in floating point | +1.76% | −0.31% | +0.45% | 5/5 |
| Vector softmax with midpoint check on significand bits | +1.80% | +0.96% | +1.05% | 5/5 |

The audit control decoded at a median of 28.05 tok/s. The bitwise midpoint variant reached 28.35 tok/s. All variants returned the inventory code, threshold and date on the audit follow-up. Peak RSS differed by less than 2 MiB in each matched comparison of this follow-up.

A separate prototype varied the number of cache positions visited before moving to the next group of query heads. The head-specific floating-point operations ran in the same order. The screening test used 17,800 characters of reports, seed 44 and two turns of 160 tokens. The existing kernel visits groups in blocks of 256 positions. All three alternative sizes reproduced both answers byte for byte.

| Cache positions per block | First turn, tok/s | Follow-up, tok/s | Paired change |
| ---: | ---: | ---: | ---: |
| 256 (reference) | 28.31 | 28.00 | 0% |
| 32 | 28.21 | 28.37 | +0.48% |
| 64 | 28.48 | 28.41 | +1.03% |
| 128 | 28.21 | 28.49 | +0.70% |

A holdout compared the 64-position block, a packed reduction of the four attention dot products using the existing addition order, and the bitwise softmax prototype enabled at 4,096 cached positions. It used two short requests, a 23,300-character report handoff with an inventory follow-up, and an F16 control. The holdout report handoff generated two answers of 192 tokens with seed 815. Every measured transcript matched its reference byte for byte.

| Holdout variant | Short turns | Long handoff | Decision |
| --- | ---: | ---: | --- |
| 64-position blocks | +2.62% on one turn | −1.32% | Discarded |
| Pack the reductions of four dot products | +1.56% | −0.16% | Discarded |
| Bitwise softmax at 4,096 cached positions | −0.52% | +0.98% | Retested with a separately compiled scalar short loop |

The production build keeps the bitwise softmax for grouped Q8_0 decode at 4,096 or more cached positions on glibc with AVX-512VL and FMA and round-to-nearest mode. It keeps a separately compiled scalar loop for the short path. The exponential implementation matched `expf` for all 1,117,782,017 float inputs from −80 through negative zero on the test host. The scalar path handles other arguments and configurations.

The final comparison used the CMake `LFM3ngine-bench` target and alternated the reference and candidate run order. It included the three short prompts with seeds 2026, 711 and 52, both turns of the 19,000-character audit with seed 19, and a 4,096-token F16 control with seed 52. The Q8_0 turns generated 192 tokens each. The F16 turn generated 96. All six responses matched byte for byte.

| Production check | Reference, tok/s | Candidate, tok/s | Paired change |
| --- | ---: | ---: | ---: |
| Long audit, first turn | 27.96 | 28.18 | +0.79% |
| Long audit, inventory follow-up | 27.63 | 28.16 | +1.92% |
| Long audit, median | 27.80 | 28.17 | +1.35% |
| Short turns, scalar path | 29.39 | 29.81 | +1.43% observed |
| F16 control | 29.58 | 30.24 | +2.23% observed |

Both long-context turns improved, alongside the gains of +1.05% and +0.98% from the two prototype comparisons. The short and F16 controls use their scalar or F16 kernels, respectively. Their timings include ordinary run-to-run variation. The candidate peaked at 128 KiB more RSS in the paired audit. The module's ELF text section grew by 1,088 bytes and its data and BSS sizes were unchanged. The production softmax is kept. The other follow-up variants were discarded.

A smoke test of the actual terminal verified deferred loading and context reuse. `/status` showed 2.2 MiB RSS before the first question. The Q8_0 context held 5,451 tokens after the first answer and 5,511 after the second. The terminal returned the expected inventory code and numeric threshold.

## Short-path mask retest

The original fast-mask result of +3.59% came from one SQLite response. The retest used the retained production softmax as the reference and enabled the fast mask only in the existing short Q8_0 decode path, which applies through 1,024 positions. The change scanned backward over the mask to skip trailing excluded positions, wrote empty reduction partials directly, and bypassed the half-to-float conversion for positive zero. It kept the arithmetic and position order for active keys.

Both CMake Release builds used the same GGUF, 32,000-token context budget and four pinned physical cores. The SQLite request used seed 52 and a 144-token cap. The Linux and fiction requests used seeds 2026 and 711 and a 192-token cap. Each short request ran twice per build. The intermediate conversations used approximately 950 and 2,300 characters of project reports, with two 128-token responses per conversation. A 4,800-character conversation exercised the grouped path outside the change. Every transcript matched the reference byte for byte.

| Workload | Paired turns | Reference median, tok/s | Candidate median, tok/s | Median paired change | Paired range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short requests | 6 | 29.89 | 29.91 | +0.10% | −2.40% to +2.00% |
| Intermediate conversations | 4 | 30.42 | 30.04 | −0.52% | −2.94% to +0.46% |
| Grouped-path control | 2 | 29.50 | 30.04 | +1.85% | +1.55% to +2.15% |

The two SQLite repetitions changed by +0.17% and +2.00%. The fiction request changed by +1.31% and −2.40% across its two runs with the same seed. The grouped-path control follows the same mask handling in both builds. The short-path variant was removed after the matched tests. The retest sources and timings are in `/tmp/lfm3-short-mask.Hx6T`.

## Inputs and reproduction

The main comparison used these prompts verbatim.

1. Explique comment Linux gère les pages anonymes et les pages de fichiers quand la mémoire manque. Donne un exemple concret avec un serveur web et une base de données.
2. Write the opening scene of a science fiction story about a lighthouse keeper who hears a distress call from a ship that vanished decades ago. Include dialogue and physical details.
3. Design a Python and SQLite job queue for two concurrent workers. Include the schema and example code for claiming a job, recovering after a crash, and retrying.

The holdout used these prompts.

1. Explique comment déterminer si une pompe à chaleur est adaptée à une maison ancienne. Donne les mesures utiles, un exemple chiffré et les erreurs courantes.
2. Write the opening of a short story in which a watchmaker finds a pocket watch running backward. Set the scene in a busy railway station and introduce a second character.
3. Implement a C11 circular buffer for bytes with fixed capacity. Explain how your implementation distinguishes a full buffer from an empty one and handles wraparound.

The layer-skipping and speculative prototypes, runner and individual timings from this session are in `/tmp/lfm3-cerebras-together.WETccK`. The prototype applies `PROBE_STATIC_MASK` throughout the turn and `PROBE_DRAFT_MASK` only to draft passes. Masks are hexadecimal. `PROBE_SPEC_WIDTH` selects the maximum batch width, `PROBE_MARGIN` selects the draft confidence cutoff, and `PROBE_PACKED=1` selects the shared output projection. The production binary accepts the same benchmark command without these settings. The attention prototypes and paired timings are in `/tmp/lfm3-cpu-confirm.HoXzr1`.

```sh
cmake --build build --target LFM3ngine-bench --parallel 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
prompt='Explique comment Linux gère les pages anonymes et les pages de fichiers quand la mémoire manque. Donne un exemple concret avec un serveur web et une base de données.'
cat "$model" >/dev/null
/usr/bin/time -f '%e s %M KiB' taskset -c 0-3 ./build/LFM3ngine-bench \
  --model "$model" -t 4 -c 32000 -n 112 -s 2026 -p "$prompt"
```
