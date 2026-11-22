# Mini Inference

Lightweight Linux chat for the local Ternary Bonsai 2 2B model. Place the
GGUF at `model/Ternary-Bonsai-2-2B-PQ2_0.gguf`.

## Download the model

Download the GGUF from [Prism ML](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)
after cloning. Git ignores the 517 MB model file.

```sh
mkdir -p model
model_file=model/Ternary-Bonsai-2-2B-PQ2_0.gguf
curl -fL --retry 3 -o "$model_file.part" \
  https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/683f7be2629342a50987627b40881e54761a2430/Ternary-Bonsai-2-2B-PQ2_0.gguf &&
  printf '%s  %s\n' d5f01a4ecaf49239653308ee732ad1a0c5f802c0ddb997549fc7b694c8b45928 "$model_file.part" |
  sha256sum --check - &&
  mv "$model_file.part" "$model_file"
```

## Build and run

You need CMake 3.22 or later, C and C++ compilers, and network access during
initial configuration to fetch the backend. The GUI also requires pkg-config
and the GTK 3 headers (`libgtk-3-dev` on Debian and Ubuntu).

```sh
cmake -S . -B build-gtk-verified
cmake --build build-gtk-verified --target mini-inference --parallel 4
./build-gtk-verified/mini-inference
```

To build a terminal-only version with the Prism backend, run these commands.

```sh
cmake -S . -B build-cli-verified -DMINI_GUI=OFF -DMINI_IK=OFF
cmake --build build-cli-verified --target mini-inference --parallel 4
./build-cli-verified/mini-inference
```

The terminal build reads one question per line and keeps the conversation
across questions. Press Ctrl+D to exit.

If CMake reports that the project has moved, configure a fresh build
directory with `-B`. The cache stores absolute paths.

### CPU prompt lookup

The IK backend automatically checks for repeated passages in both GTK and
terminal conversations. This accelerates editing, copying and responses that reuse
long passages from the conversation. When the latest five token IDs match
an earlier passage, Bonsai evaluates the pending token and four candidate
successors in one batch. The normal sampler selects each output token from
the corresponding Bonsai logits. On a mismatch the engine restores the CPU
checkpoint, replays the accepted inputs and continues with the selected token.
The engine also allocates a token history and additional verification buffers.

### Output shortlist

GTK and the terminal use the shortlist by default with the IK backend,
AVX-512 VBMI, and the repacked Bonsai 2 2B PQ2_0 model. For single output
rows, the CPU scores the vocabulary using the first half of the projection. Each worker ranks groups of 64 tokens by
their highest partial score and completes the top eighth of its groups,
resuming the original floating-point accumulation. The final 512 token
IDs, which include the end-of-generation tokens, are always scored in
full. Batched prompt-lookup verification uses the full vocabulary.

The shortlist can change replies because the sampler only sees the completed
scores. On other configurations, the engine scores the full vocabulary. Build the benchmark target to compare against a saved full-vocabulary build.

```sh
cmake --build build-gtk-verified --target mini-inference-bench --parallel 4
python3 tools/bench_decode.py build-gtk-verified/mini-inference-bench \
  --reference /path/to/full-vocab/mini-inference --allow-output-differences \
  --runs 5 --tokens 384 --threads 4
```

## Response length

The chat asks the model to develop explanations and respect the requested
length. The default limit is 1,024 generated tokens per reply. Generation can
end earlier when the model finishes the answer. The conversation has a
4,096-token context.

In a 16-token IK run on the i7-1195G7, increasing the context from 1,024 to
4,096 tokens added about 36 MiB of peak resident memory.

## Measure throughput

The IK backend prioritizes distinct physical cores within the process's
allowed CPU set. With AVX-512 VBMI and four available cores, the repacked model
uses four workers. Flash Attention keeps the three-worker reduction order.
Machines with fewer available cores and builds without this SIMD path use up
to three workers automatically. The separate benchmark executable accepts
thread counts, prompts, seeds, and token limits.

```sh
cmake --build build-gtk-verified --target mini-inference-bench --parallel 4
./build-gtk-verified/mini-inference-bench --greedy --context 4096 --max-tokens 384 \
  --prompt 'Write a detailed science fiction story about an explorer visiting Mars. Develop the characters, explore the landscape, and include dialogue. Write at least 1000 words.'
```

For repeated measurements, run `python3 tools/bench_decode.py build-gtk-verified/mini-inference-bench`
from the repository root. Add `--reference /path/to/previous/mini-inference` to
alternate the binaries and verify their output. Use `--prompt` and `--seed` to
measure a particular conversation starter with sampling.

Before the shortlist was introduced, five pairs of 384-token runs on the
i7-1195G7 produced identical text. Median throughput rose from **51.92 to
53.79 tok/s (+3.6%)** against commit `cd4a218`. The ranges were 51.59–53.16
and 53.60–54.71 tok/s. Median time to first token went from 0.36 to 0.37 s.

In the preceding comparison, median throughput rose from **49.00 to 51.94 tok/s
(+6.0%)**. The first token arrived in 0.36 s, down from 0.41 s. Five
interleaved runs per version used the command above and the same PQ2_0
GGUF, system prompt, and 4,096-token context. The reference used the kernels
from commit `87f4f37` and three workers. The current build selected four
workers. Each run generated the same 384 tokens. Throughput is measured
between the first and last tokens.

A separate 1,024-token run per version produced identical text at 48.24
tok/s on the reference and 51.24 tok/s on the current build.

Across seven prompts, including a prompt longer than one prefill batch, the
reference and current build produced identical output in greedy mode and with
seed 2026. All 1,616 sampled token IDs and full-vocabulary logit checksums
matched with the same system prompt.

The compact layout reads 28 bytes per 128 weights in the tied output
projection, the FFN gate and up projections, and the recurrent block's joint
QKV projection. The IK R8 layout uses 34 bytes. The runtime packing retains
the original ternary values and FP16 scales.

## Optimization record

### Output shortlist and exact ternary kernel trials

The shortlist uses the PQ2_0 output matrix itself as a first-pass predictor.
It reuses the partial sums when it reads the rest of the weights for a
selected group. With four workers, it completes about 13% of the groups
and reads about 56% of the output weights per single-row evaluation before
counting prefetches.

On the i7-1195G7, five alternating pairs used four workers and a 4,096-token
context. Both modes generated the requested number of tokens in every run.
The generated text differed between modes in both workloads.

| Workload | Full vocabulary | Shortlist | Change | Median first-token time |
| --- | ---: | ---: | ---: | ---: |
| Mars story, greedy, 384 tokens | 56.65 tok/s | 59.32 tok/s | +4.71% | 0.34 to 0.33 s |
| Linux page cache in French, seed 2026, 192 tokens | 58.48 tok/s | 61.10 tok/s | +4.48% | 0.40 to 0.40 s |

Three additional Mars pairs compared full-vocabulary mode with the build
from before the shortlist integration. The text matched in all pairs.
Median throughput went from 56.83 to 56.58 tok/s.

The exploratory six-block prefix reached 61.96 tok/s versus 57.22 tok/s on
the 192-token Mars story. In forced replay across five 128-token prompts,
it matched 633 of 640 greedy next-token choices. It first differed on the
French, Japanese, and Arabic prompts. The eight-block prefix reached
60.12 tok/s in the same Mars sweep and matched all 640 next-token choices
on those short trajectories. The default shortlist uses the eight-block prefix. Longer generations can diverge.

In a separate seven-prompt replay, both modes received the same token
history at every step. The eight-block shortlist matched 862 of 862
greedy selections and 852 of 862 selections with seed 2026. The logits
in all 15,872 retained groups checked over 32 steps matched bit for bit.

The exact-kernel trials below preserve the ternary weights and FP16 scales.
They used alternating runs on the i7-1195G7 with four workers and a
4,096-token context. All pairs produced the same output.

| Trial | Workload | Pairs | Reference | Trial |
| --- | --- | ---: | ---: | ---: |
| Store dot products as two signed radix-255 digits | Mars, 256 tokens | 3 | 57.39 tok/s | 56.54 tok/s |
| Accumulate six groups at a time as two signed radix-32 digits | Mars, 384 tokens | 5 | 56.88 tok/s | 56.77 tok/s |
| Same radix-32 kernel | French, 192 tokens, seed 2026 | 5 | 58.65 tok/s | 58.42 tok/s |
| Same radix-32 kernel | Repeated sentence, 139 tokens | 3 | 100.31 tok/s | 101.23 tok/s |
| Four-trit signed tables with radix-32 accumulation | Mars, 256 tokens | 3 | 57.38 tok/s | 51.27 tok/s |
| Store a range-coded FP16 scale and the last three trits in 16 bits | Mars, 256 tokens | 4 | 57.09 tok/s | 57.53 tok/s |

The scale-packing trial reduced the tied output payload from 28 to 27
bytes per 128 weights. Its runs ranged from 54.62 to 57.68 tok/s. These exact
kernel alternatives remained benchmark prototypes.

### Decode kernels and recurrent state

The starting build from commit `cbc7485` reached a median of 50.98 tok/s
(45.00–56.67) across four 192-token runs on the i7-1195G7. Each trial below
alternated the starting build and the trial build with four workers, a
4,096-token context, and the same PQ2_0 model. The Mars story used greedy
sampling. The French explanation of the Linux page cache used seed 2026.
All paired runs produced identical text and token counts.

| Trial | Workload | Pairs | Reference | Trial | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Precompute positive and negative AVX-512 lookup entries | Mars, 192 tokens | 4 | 56.81 tok/s | 54.61 tok/s | −3.88% |
| Rotate and quantize each activation block before one barrier | Mars, 384 tokens | 4 | 56.47 tok/s | 56.22 tok/s | −0.43% |
| Assign contiguous weight ranges per worker, with work stealing | Mars, 384 tokens | 4 | 56.36 tok/s | 54.38 tok/s | −3.51% |
| Build the upper two trits as a separate lookup | Mars, 384 tokens | 4 | 56.58 tok/s | 56.28 tok/s | −0.52% |
| Use signed byte lookups when the exact dot product fits | Mars, 384 tokens | 4 | 56.82 tok/s | 57.33 tok/s | +0.91% |
| Same bounded byte lookup | French, 192 tokens | 4 | 58.25 tok/s | 57.74 tok/s | −0.88% |
| Update 64 recurrent-state rows at a time and omit the initial copy | Mars, 384 tokens | 4 | 56.42 tok/s | 56.64 tok/s | +0.38% |
| Same 64-row state update | French, 192 tokens | 4 | 57.96 tok/s | 57.86 tok/s | −0.17% |
| Update the full recurrent head directly from the previous state | Mars, 384 tokens | 3 | 57.31 tok/s | 57.99 tok/s | +1.19% |
| Same full-head state update | French, 192 tokens | 3 | 57.98 tok/s | 58.58 tok/s | +1.03% |
| Repeat the full-head state update | French, 192 tokens | 4 | 58.18 tok/s | 58.39 tok/s | +0.35% |
| Keep SIMD accumulators in the same registers across lookup groups | Mars, 384 tokens | 4 | 57.52 tok/s | 57.69 tok/s | +0.30% |
| Reorder SIMD rows once after all blocks have accumulated | Mars, 384 tokens | 4 | 56.56 tok/s | 56.97 tok/s | +0.72% |
| Same delayed row reordering | French, 192 tokens | 4 | 57.91 tok/s | 57.97 tok/s | +0.10% |

The full-head recurrent update is enabled on the AVX-512 single-token,
single-sequence path for 128-element heads. It projects the previous state
directly and writes each updated head without first copying the old state.
The other trials were discarded. The final build won seven of eight pairs.

| Final build | Pairs | Reference | Final | Change |
| --- | ---: | ---: | ---: | ---: |
| Mars story, 384 tokens | 4 | 56.23 tok/s | 56.67 tok/s | +0.79% |
| Linux page cache in French, 192 tokens | 4 | 58.33 tok/s | 58.58 tok/s | +0.42% |

The final build matched 716 full-vocabulary logit checksums on the story,
the French explanation, and a repeated-sentence workload. A four-turn
comparison also matched through context reuse, cancellation and reset.
Two further 64-token checks matched at three workers and at one worker
with `--low-memory`.

In a separate instrumented run covering 96 single-token graphs, weight
projections accounted for about 88% of CPU graph time. Compact internal
projections took 39.4%, the tied output projection took 19.4%, and R8
projections took 29.1%. The recurrent-state update accounted for 4.1%.

### Fusing signs into the CPU Hadamard rotation

The starting build reached a median of 56.28 tok/s (55.20–56.55) across
five 192-token runs on the i7-1195G7. Each trial below alternated five runs
per build with four workers, a 4,096-token context, the same PQ2_0 model,
and the greedy Mars story prompt.

| Trial | Reference | Trial | Change | Decision |
| --- | ---: | ---: | ---: | --- |
| Arrange packed rows in the order produced by SIMD byte unpacks | 56.38 tok/s | 55.77 tok/s | −1.08% | Discarded |
| Divide quantization and lookup preparation among workers, then share the tables | 56.34 tok/s | 56.35 tok/s | +0.02% | Discarded |
| Apply the signs while loading the first Hadamard butterfly stages | 56.19 tok/s | 57.07 tok/s | +1.57% | Kept |

The fused rotation removes a separate graph operation and its intermediate
activation. Tracing confirmed that the feed-forward gate and up projections
use distinct rotated activations, so a prototype that required them to share
one activation did not run on Bonsai.

| Follow-up workload | Tokens | Pairs | Reference | Fused rotation |
| --- | ---: | ---: | ---: | ---: |
| Mars story, greedy | 384 | 4 | 56.94 tok/s | 57.63 tok/s |
| Explain the Linux page cache in French, seed 2026 | 192 | 4 | 57.24 tok/s | 58.02 tok/s |
| Repeat an English sentence, greedy | 139 | 4 | 99.31 tok/s | 100.40 tok/s |

Each comparison generated identical text and token counts. The shared
lookup variant also ran three additional pairs on the 384-token story
(57.00 vs. 56.44 tok/s) and the French explanation (57.16 tok/s each).
The reference and fused rotation matched all 716 full-vocabulary logit
checksums across the three follow-up workloads. A separate four-turn chat
matched through context reuse, cancellation and reset.
Three final pairs per workload confirmed 56.81 to 57.84 tok/s on the
384-token story and 57.35 to 58.11 tok/s on the French explanation.

### Verifying multiple tokens per CPU pass

On the i7-1195G7, alternating runs with four workers, a 4,096-token
context and a 192-token limit gave the following median decode rates.
All paired responses matched byte for byte.

| Workload | Generated tokens | Pairs | Ordinary decode | Prompt lookup |
| --- | ---: | ---: | ---: | ---: |
| Repeat an English sentence, greedy | 139 | 3 | 25.34 tok/s | 52.43 tok/s |
| Rename a variable in a supplied Python function, greedy | 53 | 2 | 25.94 tok/s | 39.59 tok/s |
| Generate a Mars story, greedy | 192 | 2 | 25.61 tok/s | 25.19 tok/s |
| Explain a Linux SSD read, greedy | 192 | 2 | 25.81 tok/s | 25.86 tok/s |
| Repeat the same sentence, seed 2026 | 139 | 1 | 25.77 tok/s | 48.34 tok/s |

To repeat the comparison, point `baseline` at a saved binary from before
prompt lookup became the default and run it with its ordinary settings.

```sh
binary=build-gtk-verified/mini-inference-bench
baseline=/path/to/previous/mini-inference
python3 tools/bench_decode.py "$binary" --reference "$baseline" \
  --threads 4 --runs 3 --tokens 192 \
  --prompt 'Repeat the following sentence exactly twenty times, one per line: The copper kettle whistles softly before the water starts to boil.'
```

An initial three-token matching rule attempted ten batches on the Linux
explanation and had nine partial or complete rejections. The five-token
rule avoids some of that replay cost. A separate diagnostic supplied
recorded tokens as ideal candidates on the Mars story. Even with correct
inputs, batched greedy evaluation first selected a different token after
111 matching tokens. The full model verifies every proposal, but batching
can change numerical results. These short paired tests measure output
agreement on these prompts, not general model quality.

### Small draft predictor for open-ended chat

The experimental predictor used Bonsai's tokenizer on 8.0 MB of locally
installed technical documentation (2,277,315 tokens). For suffixes one to
three tokens long it stored the most frequent successor if it appeared at
least four times and accounted for at least 70% of observations. The
62,543-entry table occupied about 0.95 MiB. After a prompt-lookup miss it
could propose one to four tokens from this external table. Bonsai verified
the proposals with the same sampler and CPU checkpoint as prompt lookup.

The i7-1195G7 ran two alternating pairs per prompt with four threads, a
4,096-token context, greedy sampling and 128 generated tokens. Both builds
used automatic prompt lookup. All three paired texts matched byte for byte.
Counts below are per response, including proposals discarded after an
earlier mismatch in the same batch.

| Prompt | Baseline tok/s | With predictor tok/s | Proposed | Accepted | Batches needing replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Explain the Linux page cache (English) | 25.34 | 23.12 | 18 | 3 | 10 of 13 |
| Story about a baker discovering a compass (English) | 26.27 | 25.32 | 3 | 1 | 2 of 3 |
| Protect tomatoes from the wind (French) | 26.34–58.05 | 24.67–30.02 | 7 | 1 | 2 of 3 |

The English rows give medians. The French row gives individual-run ranges
because throughput changed abruptly during its second pair. Two additional
French pairs in the faster regime gave medians of 52.74 tok/s for the baseline
and 51.69 tok/s for the predictor, with identical output. On the Linux
prompt, the entire table lookup workload took about 1 ms per response.
Checkpointing and batched verification took 0.78 s and restoring and
replaying accepted inputs added 0.34–0.36 s. Only three extra tokens were
accepted. The shipped decoder uses conversation lookup alone.

For the next experiment, collect next-token predictions from Bonsai on
representative French and English chats and train a draft predictor on
those examples. Evaluate on separate conversations and record accepted
tokens per batch, replay time and end-to-end throughput before shipping it.

### CPU lookup-loop and RAM page-size trials

On the i7-1195G7, each pair used the same local PQ2_0 GGUF, four workers,
a 4,096-token context and alternating run order. The reference included
the dynamic compact-projection scheduler described below. Generated text
and token counts matched within every pair.

| Trial | Prompt and runs per variant | Reference median | Trial median |
| --- | --- | ---: | ---: |
| Unroll the 26-group AVX-512 lookup loop by four | Greedy Mars story, 4 × 192 tokens | 25.15 tok/s | 25.51 tok/s |
| Same unroll | Linux SSD read explanation, seed 2026, 3 × 384 tokens | 25.47 tok/s | 25.09 tok/s |
| Extend transparent huge-page advice to glibc allocations | Greedy Mars story, 4 × 192 tokens | 25.52 tok/s | 25.36 tok/s |

The unroll exposed independent lookups to the CPU. Its small gain on the
short prompt reversed in all three longer pairs, so the original loop remains.
For the memory trial, the same executable ran with and without
`GLIBC_TUNABLES=glibc.malloc.hugetlb=1` on glibc 2.39. IK already requests
transparent huge pages for large CPU buffers. In a separate 64-token run per
setting, peak sampled anonymous huge-page coverage rose from 670 to 750 MiB.
The broader setting gave no measured throughput benefit.

The subsequent prompt-lookup trial above tests this idea with a CPU checkpoint.
For an ARM deployment, benchmark the actual board before choosing a lookup
layout. [T-MAC](https://github.com/microsoft/T-MAC) provides low-bit CPU
kernels for comparison.

### Decode scheduling under concurrent CPU load

During a single-token decode, each worker takes the next 64-row tile of a
compact projection as it becomes available. A preempted worker holds at
most one tile. Workers prepare their lookup tables locally, and the existing
activation barrier also publishes the tile counter.

The final build and commit `8bc1226` used the same GGUF, four workers,
a 4,096-token context, and the greedy Mars prompt above. Four alternating
pairs per condition produced identical text.

| Condition | Reference median and range | Final median and range |
| --- | --- | --- |
| No added CPU load, 192 generated tokens | 24.59 tok/s (24.10–25.06) | 25.71 tok/s (25.10–25.83), +4.6% |
| Two busy loops pinned to logical CPUs 0 and 5, 128 generated tokens | 15.70 tok/s (15.38–16.01) | 16.99 tok/s (16.89–17.07), +8.2% |

The two busy loops compete with decode workers on separate physical cores.
In a three-run sweep under that load, grouping two or four tiles per claim
gave lower medians than claiming one at a time. Applying dynamic scheduling
to the separate R8 projections also helped under load, with an inconclusive
21.62–30.63 tok/s range across three runs without added load. The final
scheduler applies to compact projections.

The final build matched all 480 full-vocabulary logit checksums across
five prompts, in greedy mode and with seed 2026. A separate three-turn
check covered context reuse and reset. In three additional pairs on the
long prefill prompt, median time to the first token fell from 5.23 to
4.88 s.

### Paired prefill and kernel experiments

The i7-1195G7 reference from commit `8bc1226` ran at 21.23–28.43 tok/s
over three 384-token runs in an earlier session. A four-core sequential read of
436.6 MB reached 21.05–21.65 GB/s. At 70 tok/s the current projections alone
would require about 30.6 GB/s if every weight were read from RAM once for
each token.

| Experiment | Median decode throughput | Result |
| --- | --- | --- |
| Split each five-trit lookup value into two signed byte sums | 23.93 vs. 24.03 tok/s | Kept the original lookup. |
| Four trits per byte with VNNI lookup preparation | 21.84 vs. 24.34 tok/s | Kept five trits per byte. |
| Pack four adjacent 128-weight blocks together to keep their lookups in L1 | 24.23 vs. 24.05 tok/s | The ranges overlapped. |
| Extract the sign masks in SIMD instead of using scalar bit extraction | 24.24 vs. 24.49 tok/s | Kept the original sign extraction. |

Each comparison alternated three runs per executable, with the same model,
4,096-token context, and greedy Mars prompt. Each pair generated identical
text. These runs used 128 or 192 generated tokens. A separate 96-token
thread sweep favored three workers for throughput in this session
(25.47 vs. 24.20 tok/s at four workers), with the first token at 0.52 s
instead of 0.45 s.

The compact kernel now processes prompt tokens in pairs, sharing the loaded
weight codes and their sign masks. Each token keeps its own lookup tables
and accumulation order. Five alternating 192-token runs per build yielded
24.24 tok/s for the reference and 24.28 tok/s with paired prefill, with
overlapping ranges. Median time to first token on the Mars prompt went from
0.53 to 0.50 s. On a prompt spanning several prefill batches, three
alternating runs per build reduced the median from 5.32 to 5.04 s. The text
was identical in both benchmarks. Across five prompts in greedy mode and
with seed 2026, all 480 full-vocabulary logit checksums matched.

### Earlier CPU measurements

The compact kernel prefetches eight cache lines ahead. The four-worker Linux
x86-64 decode path publishes each worker's barrier arrival on a separate cache
line. Experiments also covered larger tiles, three-trit lookup tables, GFNI
sign correction, shared activation tables and multiple prefetch distances.
The three-trit layout reached 50.72 tok/s versus 52.06 for its reference.

The PQ2 projections occupy 436.6 MB in their active layouts, counting the
tied output once. Reading that volume per token at 100 tok/s would require
43.7 GB/s. A separate four-core sequential read of a 436.6 MB buffer reached
31.4–32.9 GB/s over six trials on this machine.

These exploratory runs used four workers and generations of 192 to 384
tokens on the i7-1195G7.

| Experiment | Result | Decision |
| --- | --- | --- |
| Compact recurrent projections | With the joint QKV projection added to the previous compact set, the median went from 51.59 to 52.52 tok/s. Adding the recurrent gate as well reached 52.23 tok/s. Two additional 384-token runs went from 52.40 to 53.15 tok/s with compact QKV at four workers. | Pack the joint QKV projection. |
| Four trits with 16-bit table lookups | 47.38 tok/s versus 51.89 with the five-trit kernel in the same sweep. | Retain five trits per byte. |
| Share the lookup across adjacent tiles | Two tiles reached 50.82 tok/s and four reached 46.43 tok/s. | Stream one tile at a time. |
| Fuse FFN gate and up, or prepare lookups using packed byte multiplies | Fusion reached 52.15 tok/s. Packed byte multiplies reached 51.93 versus 51.63 in a separate sweep. | Retain the existing kernel. |

The GGUF contains 32.5–32.8% zero weights across its PQ2_0 projections. The
BITCOS storage layout becomes smaller than five-trit packing above 37.5%
zeros. The model publisher reports that draft-head speculation was slower on
everyday prompts for this model and ships it without a draft head.
[BITCOS paper](https://arxiv.org/abs/2609.16338),
[Prism model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf#speculative-decoding).

### Compact FFN experiments

In the previous three-worker comparison, vectorized lookup preparation and
compact packing of gate and up raised the median from **48.09 to 48.92 tok/s
(+1.73%)**. Five interleaved 128-token runs per version used the same PQ2_0
GGUF, with commit `335170a` as the baseline. Time to the first token rose
from 0.22 to 0.28 s. Across five prompts in greedy mode and with seed 2026,
all 1,280 token IDs and their full-vocabulary logit checksums matched at
three threads.

| Experiment | Result | Decision |
| --- | --- | --- |
| Thread sweep with the original attention schedule | Two threads reached 44.24 tok/s and four reached 50.35–50.57. Five, six, and eight reached 47.22, 47.11, and 43.42 respectively. Four threads produced a different greedy token sequence from three on the Mars prompt. | The current four-worker schedule keeps the reference attention reduction order. |
| Compact FFN gate and up with SIMD lookup preparation | Around 51.3–51.8 tok/s in exploratory four-thread runs. The earlier scalar preparation cost too much on intermediate layers. | Pack the gate and up projections. |
| Compact FFN down or all eligible projections | Compact down alone reached 48.98 tok/s. Compacting all eligible projections reached 52.00 on the short prompt. On a long prompt, that variant took 2.79 s to the first token, versus 1.94 s with compact gate and up at a similar decoding rate. | Keep the existing IQK layout for down. |
| VNNI loop restructuring, GFNI unpacking, and software prefetch | The fastest variants stayed within ordinary run-to-run variation. Prefetching internal weights reduced throughput in exploratory runs. | Keep the existing internal IQK kernels for other projections. |

### Earlier measurements

A previous three-run comparison on this processor reported **23.17 to
24.50 tok/s** at each version's defaults. Median time to first token was
0.28 to 0.33 s. The experiments below include runs with varying background load.

| Experiment | Result | Decision |
| --- | --- | --- |
| IK thread count and affinity | Tested 2–8 threads. Three threads reached 24.5–24.8 tok/s in later runs, versus 23.5 at four, 23.6 at two, and lower rates at five, six, and eight. The eight-thread run overlapped a build. Pinning alone showed small, variable gains. | Keep three threads by default and prioritize distinct allowed cores. |
| AVX2 logit scan | Identical output in a fixed-seed, 96-token comparison at three threads. End-to-end timings were close to the scalar scan. | Keep the SIMD scan and scalar fallback. |
| Qwen 3.5 M-RoPE positions | The IK path read four position sections from a buffer holding one. Supplying all four fixed the out-of-bounds access. GTK context reuse and a single-CPU run passed. | Keep the correctness fix. |
| Five vs. four trits per byte in the tied output projection | The four-trit variant used 34 bytes per 128 weights versus 28 and was slower overall. Greedy outputs matched at the same thread count after the M-RoPE fix. | Keep the five-trit layout. |
| Four independent AVX-512 VNNI accumulators | Greedy outputs matched. At three threads, runs reached 24.37–24.42 tok/s versus 24.11–24.31 with the previous kernel and CPU affinity. Four-thread results overlapped. | Drop the extra kernel patch. |
| Compact packing across the feed-forward layers | Packing gate, up, and down weights caused the fused up/gate operation to abort. Packing only the down projection ran, but scored 21.41 tok/s in one trial versus 24.78 for the reference run and increased first-token latency from 0.32 to 0.46 s. | Keep compact packing limited to the tied output. |
| PTQ1_0 on CPU | The denser model reached 18.53 tok/s and 0.51 s to first token at three threads. | Keep PQ2_0 as the default model. |
| Prism Vulkan on Intel Iris Xe | Full PQ2_0 offload reached 8.44 tok/s and 2.99 s to first token. PTQ1_0 did not finish within the 40-second test window. | Keep CPU inference on this machine. |
| Low-memory mode and headless Prism | Both IK and Prism generated valid replies in their low-memory smoke tests. The short replies cannot establish sustained throughput. | The terminal Prism build uses mapped weights. |

## GTK accessibility bus warning

If GTK reports a missing `at-spi/bus_0` socket in a systemd desktop session
with AT-SPI, restart the user service and relaunch the chat.

```sh
systemctl --user restart at-spi-dbus-bus.service
gdbus call --session --dest org.a11y.Bus --object-path /org/a11y/bus --method org.a11y.Bus.GetAddress
```
