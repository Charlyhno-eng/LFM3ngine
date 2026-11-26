# Decoder architecture experiments on 26 November 2026

The reference is `ff96eba` with the striped vocabulary projection from the
[first November 26 experiment](decode-2026-11-26.md). The native Release IK
build uses GCC 13.3 and OpenMP on the i7-1195G7. Runs use a 4,096-token context
and four workers pinned to separate physical cores, except where noted.
Variants ran in alternating order under the [benchmark
protocol](benchmarking.md) on local GGUFs. Peak RSS comes from
`/usr/bin/time` and includes model loading. The [workload
definitions](decode-2026-11-25.md) give the story,
French explanation, reproduction, and repetition prompts used across these
experiments.

The initial three-run Bonsai 2 2B reference reached **60.38 tok/s**
(60.21–60.73) on the 384-token greedy Mars story. Median first-token time
was 0.33 s and median peak RSS was 792.81 MiB.

## Choosing a passage for speculative verification

The earlier engine selected the most recent five-token match in the
conversation that had four known successors. In copied text, the same five
tokens can appear on multiple lines with different values next. The new
search ranks eligible matches by suffix length up to 24 tokens. The most
recent match wins a tie. The five-row verification still evaluates the
pending token and four known successors with the target model.

The initial 2B copy sweep confirmed 106.05 tok/s with the reference and
145.83 tok/s with the longer suffix, across two pairs of 224-token runs.
Both variants generated the same text. The two-run repetition sweep
reached 136.03 and 131.97 tok/s, respectively. Allowing variable-length
verification when the best match had fewer than four known successors
reached 145.43 tok/s on copy and 136.92 tok/s on repetition in that sweep.

An instrumented copy run counted 53 windows with the reference and 44
with the longer suffix. Windows with all five rows consumed went from
40 to 43. The reference rejected all four draft successors in 12
windows. The longer suffix had no such windows. Both runs had one
window with four rows consumed. The repetition diagnostic counted the
same 25 fully consumed and two partial windows with each build.

### Confirmation on Bonsai 2 2B

Five alternating pairs per workload tested the compiled application
engine through `mini-inference-bench`. Every pair produced the same
response and token count. Ranges are in parentheses.

| Workload | Generated tokens | Reference tok/s | Longest suffix tok/s | Median first token |
| --- | ---: | ---: | ---: | ---: |
| Mars story, greedy | 384 | 62.17 (60.45–62.40) | 61.89 (61.20–62.13) | 0.33 → 0.34 s |
| Linux page cache in French, seed 2026 | 192 | 61.50 (59.90–61.98) | 61.18 (60.60–63.52) | 0.33 → 0.33 s |
| Repeat a sentence, greedy | 139 | 135.76 (130.95–137.08) | 135.94 (134.46–136.56) | 0.31 → 0.31 s |
| Copy lines with different cities, greedy | 224 | 104.51 (102.63–104.54) | 138.82 (137.36–141.52) | 1.17 → 1.18 s |

Keep the longest-suffix search with five-row verification. Copy improved
in all five pairs, with a 32.8% increase in the median decode rate. The
other three throughput ranges overlapped. Peak RSS medians differed by
at most 0.13 MiB across the four workloads.

### Other local GGUFs

Four-worker runs used two alternating pairs for 96 tokens on each
workload, and one pair for the 27B model at 16 tokens. The output text
and token counts matched in each comparison.

| Model | Mars reference → longest suffix, tok/s | Copy reference → longest suffix, tok/s |
| --- | ---: | ---: |
| Bonsai 2 4B PQ2_0 | 24.88 → 25.11 | 44.69 → 55.69 |
| Bonsai 2 9B PQ2_0 | 13.71 → 13.71 | 24.36 → 30.45 |
| Qwen 3.5 0.8B Q4_K_M | 58.38 → 55.95 | 115.73 → 141.62 |
| Bonsai 2.5 27B PTQ1_0 | 2.64 → 2.63 | — |

On copy, median first-token time was 3.21 s for both 4B builds,
6.04 s for both 9B builds, and 0.67 s for both Qwen builds. Corresponding
peak RSS medians stayed within 0.30 MiB of the reference.

The Qwen story was repeated at 192 tokens in five alternating pairs to
check the lower rate in the shorter sweep. The output matched across
all runs. Reference and longest-suffix medians were 58.16
(57.30–58.40) and 57.65 (57.57–58.04) tok/s. Both median first-token
times were 0.23 s. Instrumentation counted three verification windows
with each build in the 96-token story.

The two-worker copy test on 2B reached 75.80 tok/s (75.36–76.24)
before and 99.77 tok/s (99.74–99.80) after, over two alternating pairs.
The same two-worker setup reached 52.50 versus 52.27 tok/s on the
192-token story. The output matched on both workloads.

### Additional output checks

Seven four-worker comparisons covered newline-delimited JSON records,
a Python copy prompt, French copy with greedy sampling and seed 2026,
an English maintenance memo, and a French Linux troubleshooting
procedure with seeds 2026 and 17. All seven produced identical output
and token counts. The Python prompt yielded a short 14-token reply.
The four-worker French copy test went from 112.27 to 139.26 tok/s in
the greedy comparison and from 111.10 to 140.01 tok/s with seed 2026.

Five further pairs on the 224-token JSON workload went from 80.99
(80.65–81.58) to 127.46 (126.36–129.38) tok/s, a 57.4% increase. The
outputs matched and both median first-token times were 1.57 s. The
prompt asked for an exact copy of 16 JSON records with the same fields
and different sensor names, greenhouse identifiers, and values.

A standalone check compared the search loop with an exhaustive
longest-match oracle on 10,000 token histories under address and
undefined behavior sanitizers. Release builds passed with the GTK/IK
and terminal/Prism combinations. A GTK engine-module smoke test covered
stopping a streamed reply, keeping its context for the next turn,
resetting, and generating a fresh reply. The local GTK verification
build used the standard dynamic XCB launcher because the previously
configured temporary musl compiler was unavailable.

### Verification in the application

The documented launcher, `./build-gtk-verified/mini-inference`, opened
the X11 welcome window before mapping GTK or the inference module.
Selecting the local Bonsai 2 2B GGUF opened the GTK chat and loaded the
IK module from that build. A sentence repetition request generated 139
tokens and the chat displayed 113.2 tok/s.

The GTK module loader also ran three alternating pairs on the city-line
copy prompt. The reference module used the previous five-token search
with the same IK libraries. The candidate was the exact shared module
loaded by the launcher. With four unpinned workers, a 4,096-token
context, and greedy sampling, median decode rate went from 87.60 to
119.58 tok/s (+36.5%). All six 224-token replies were byte-identical.
The terminal entry point generated a reply when linked with the same IK
engine. The documented terminal build uses Prism. The longer suffix
search is compiled into IK builds.

## Direct recurrent checkpoints and short suffix proposals

IK can save the state after each row of a speculative batch and restore
the state at a partially accepted boundary, as described in the
[backend checkpoint documentation](https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/parameters.md).
This avoids replaying accepted inputs, at the cost of writing extra state
for each intermediate row. The variable suffix prototype ranked suffixes
up to 24 tokens and allowed one successor from a shorter, repeatedly
observed suffix when its most recent successor had sufficient agreement.
It was inspired by model-free [SuffixDecoding](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b7aea253ab34a773967f1e4cdea9e4fb-Abstract-Conference.html).

Two runs per variant used up to 224 generated tokens. Each row reports
median tok/s for Bonsai 2 2B. Text and token counts matched across the
variants in this sweep. The checkpoint with replay is the reference.

| Variant | Mars story | French page cache, seed 2026 | Repetition | Copy |
| --- | ---: | ---: | ---: | ---: |
| Reference | 62.05 | 61.67 | 136.27 | 105.26 |
| Direct checkpoint, five rows | 61.76 | 60.09 | 130.12 | 108.13 |
| Direct checkpoint, two rows | 62.27 | 61.99 | 89.52 | 86.25 |
| Checkpoint with replay and variable suffix | 59.47 | 61.09 | 132.07 | 143.57 |
| Direct checkpoint with variable suffix, up to five rows | 60.48 | 60.88 | 129.35 | 124.73 |
| Direct checkpoint with variable suffix, up to nine rows | 61.84 | 60.84 | 110.64 | 106.91 |

On copy, the reference used 792.89 MiB peak RSS. Direct checkpoints at
five rows used 853.98–855.06 MiB across the two variants, and the nine-row
variant used 935.02 MiB. Keep the backend-local checkpoint with replay and
continue with five rows and a minimum five-token match.

## Vocabulary projection and lookup representation

The multi-row vocabulary prototype scores the first eight blocks for
all five verification rows in a shared pass. It completes a tile for all
rows when any row selects it. The per-row candidate budget was varied.
Two pairs per configuration produced identical text and token counts.

| Candidate budget per row | Repetition tok/s | Copy tok/s |
| --- | ---: | ---: |
| Reference full verification | 136.03 | 106.05 |
| One quarter of tiles per worker | 134.84 | 107.97 |
| One eighth of tiles per worker | 139.93 | 108.91 |

Keep the full vocabulary during verification. The joint shortlist gave
small gains on these examples and could omit tokens the reference would
have evaluated.

Another prototype cascaded the single-row shortlist by scoring every
tile with two, four, or six blocks and then scoring intermediate tiles
with eight blocks. The two-block stage retained half of the tiles, and
the four- and six-block stages retained a third. Two pairs per prompt
produced these medians for 192 tokens.

| First shortlist stage | Mars tok/s | French page cache tok/s | Text agreement |
| --- | ---: | ---: | --- |
| Reference | 62.12 | 60.86 | Reference |
| Two blocks | 62.64 | 62.43 | Both responses changed |
| Four blocks | 62.99 | 61.97 | Both responses changed |
| Six blocks | 62.99 | 60.92 | Both responses matched |

The six-block cascade saved a small amount of time on the story while the
French runs overlapped the reference. Keep the existing shortlist.

One compact-kernel trial selected an 8-bit lookup when the sum of absolute
quantized activations guaranteed that every entry fit. It reached
61.17 tok/s on the 192-token Mars story versus 62.12 for the paired
reference, with identical text. A second trial encoded the complete
five-trit range across two 128-entry lookup banks to avoid sign
correction. After correcting the prototype's digit order, its responses
matched the reference. Two pairs reached 58.06 versus 60.61 tok/s, and
median first-token time rose from 0.33 to 0.46 s. Keep the existing
compact kernel.

## A separate draft model and earlier layers

The external draft prototype runs a second GGUF in a second CPU context.
It advances the draft model over committed tokens, takes its greedy
prediction, and verifies the pending token and proposal with the target
model. This is a two-row instance of [speculative
decoding](https://arxiv.org/abs/2302.01318). The local models have identical
GGUF token strings and merge rules, so the same token IDs can be passed
to both contexts. The Qwen control has different token-type metadata.

Two alternating pairs per configuration used the greedy Mars story.
The prototype's draft and target each use the same four physical cores.
The benchmark reports peak RSS across both loaded models.

| Target | Draft | Checkpoint | Tokens | Reference → trial, tok/s | Reference → trial, peak MiB | Output |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Bonsai 2 2B | Qwen 0.8B | Replay | 96 | 61.25 → 30.05 | 765.41 → 1358.58 | Matched |
| Bonsai 2 2B | Qwen 0.8B | Direct | 96 | 61.25 → 34.57 | 765.41 → 1360.71 | Changed |
| Bonsai 2 9B | Qwen 0.8B | Direct | 64 | 13.80 → 13.96 | 2593.23 → 3221.64 | Matched |
| Bonsai 2.5 27B | Qwen 0.8B | Direct | 32 | 2.65 → 3.56 | 6237.62 → 6971.46 | Matched |
| Bonsai 2.5 27B | Bonsai 2 2B | Direct | 32 | 2.66 → 3.73 | 6238.54 → 7153.34 | Matched |

The two 27B drafts increased median peak RSS by about
734 and 915 MiB respectively. Median first-token time went from 7.88
to 8.09 s with the Qwen draft, and from 7.87 to 8.07 s with the Bonsai
draft. The draft models begin proposing after the first target token.

Two further Mars pairs with the Qwen draft generated identical 64-token
responses. Throughput went from 2.65 (2.64–2.65) to 3.60 (3.58–3.62)
tok/s. Median peak RSS rose from 6238.66 to 6967.63 MiB, and time to the
first token was 7.37 s for the reference and 7.87 s for the draft trial.

A 48-token check on the French page-cache prompt with seed 2026 went
from 2.56 to 3.89 tok/s. Peak RSS went from 6396.68 to 6972.25 MiB.
The two texts differed. Keep the dual-model decoder as a prototype.
It has a sustained gain on the 27B story and comes with a second
model's memory cost. The seeded response check also shows output
variance with this verification path.

The shallower variant takes the activation after an earlier layer of
the original Bonsai 2 2B and projects it through the existing output
head. Bonsai uses its published weights in this trial. This tests
early-exit agreement before investing in reuse of intermediate
activations. [LayerSkip](https://arxiv.org/abs/2404.16710) trains for
early exits and reuses the intermediate activation at verification.

The diagnostic first recorded the greedy target's continuation with
one-row decode. Each candidate then received those same token IDs and
reported its own greedy choice at each position before advancing with
the recorded token. It gives one-token agreement under a shared history.
The rates below measure that diagnostic's candidate passes.

| Layers used from the 24-layer Bonsai 2B | Mars matches out of 128 | Mars tok/s | French matches out of 128 | French tok/s |
| --- | ---: | ---: | ---: | ---: |
| 8 | 3 | 138.35 | 1 | 140.37 |
| 12 | 1 | 101.60 | 0 | 104.62 |
| 16 | 7 | 80.87 | 4 | 82.96 |
| 20 | 34 | 68.60 | 17 | 69.33 |

The complete 2B ran at 61.06 tok/s on Mars and 60.63 tok/s on the French
prompt in this diagnostic. The Qwen 0.8B draft matched 75 and 82 tokens,
respectively. With 20 layers, the shallower Bonsai candidate matched
three overlapping windows of three consecutive Mars tokens and none
on the French prompt. Keep the complete model for normal decode.

The same forced-history diagnostic compared both complete draft models
against the larger targets on the greedy Mars story.

| Target | Qwen 0.8B next-token agreement | Bonsai 2 2B next-token agreement |
| --- | ---: | ---: |
| Bonsai 2 4B | 65/96 | 67/96 |
| Bonsai 2 9B | 56/96 | 60/96 |
| Bonsai 2.5 27B | 41/64 | 48/64 |
