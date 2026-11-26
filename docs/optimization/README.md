# Mini Inference optimizations

[Active CPU paths](runtime.md) · [Benchmark commands and protocol](benchmarking.md)

## Optimization record

The measurements below are historical comparisons on the i7-1195G7.
Read each result against its own reference. Where the earlier notes only
provide an exploratory result, the record preserves the available detail.

| Area | Results and decisions |
| --- | --- |
| Graphical idle memory | [Static XCB and musl](#static-xcb-and-musl-welcome-screen) · [XCB welcome screen](#xcb-welcome-screen) · [X11 resource sampling](#x11-welcome-resource-sampling) · [Original Xlib welcome screen](#x11-welcome-before-gtk) · [Initial GTK startup reductions](#gtk-startup-without-a-model) |
| Local model selection | [Five GGUF compatibility checks and paired decode measurements](#local-model-selection) |
| LFM3 first visible text | [Direct-answer chat template and GTK streaming](#lfm3-first-visible-text) |
| First-reply inference engines | [PrismML November 26 release, IK, and research candidates](first-reply-engines-2026-11-26.md) |
| Single-token PQ2 decode | [R8 prefetch, convolution, and barrier trials](decode-pq2-prefetch-2026-11-26.md) |
| First-reply decoding with Firefox | [CPU kernel trials and paired measurements](decode-first-reply-2026-11-26.md) |
| November 26 decoder architecture trials | [Longest-suffix lookup, recurrent checkpoints, draft models, and vocabulary projection](decode-2026-11-26-architectures.md) |
| November 26 follow-up | [CPU graph profiling, projection kernels, and scheduler trials](decode-2026-11-26-followup.md) |
| November 26 decode experiments | [Five-model baseline, striped verification, and CPU kernel trials](decode-2026-11-26.md) |
| November 25 decode experiments | [Prompt lookup, projection layouts, and runtime trials](decode-2026-11-25.md) |
| Output projection | [Striped layout and grouped verification](#striped-output-projection-and-five-row-verification) · [Shortlist and exact kernel alternatives](#output-shortlist-and-exact-ternary-kernel-trials) |
| Decode kernels | [Recurrent state and SIMD variants](#decode-kernels-and-recurrent-state) · [Signed Hadamard](#fusing-signs-into-the-cpu-hadamard-rotation) · [Lookup unrolling and huge pages](#cpu-lookup-loop-and-ram-page-size-trials) |
| Speculation | [Conversation prompt lookup](#verifying-multiple-tokens-per-cpu-pass) · [External draft table](#small-draft-predictor-for-open-ended-chat) |
| CPU scheduling and packing | [Scheduling under load](#decode-scheduling-under-concurrent-cpu-load) · [Paired prefill](#paired-prefill-and-kernel-experiments) · [Four-worker decode and QKV](#four-worker-decode-compact-qkv-and-memory-bandwidth) · [Compact FFN](#compact-ffn-experiments) |
| Platform and memory | [Initial CPU, GPU and memory tests](#initial-cpu-gpu-and-memory-measurements) |

### LFM3 first visible text

Two native Release runs on the i7-1195G7 used the same LFM3 1.7B Q4_K_M GGUF,
4,096-token context, two automatic workers, seed 42, and a 384-token limit.
The prompt was « que penses tu du biocomputing ? ». A pipe measured elapsed
time from process launch, including model loading, to the first byte of the
answer. The engine separately reports the time from generation start to the
first sampled token.

| Chat template and language instruction | First byte | First sampled token | Reply language |
| --- | ---: | ---: | --- |
| Open reasoning block, original instruction | 11.44 s | 0.64 s | Spanish |
| Empty reasoning block, explicit language matching | 1.13 s | 0.88 s | French |

Keep the direct-answer template and the revised language instruction. GTK also
queues the first complete UTF-8 fragment immediately and continues batching
later updates. In an isolated X11 smoke test, the transcript showed French
text while the generation status and Stop button were still visible.

### X11 welcome before GTK

The original X11 welcome screen drew with Xlib and the X server's fonts. The first
model chooser runs in a child process. Canceling closes that process and
leaves the launcher running. Accepting replaces the launcher with the GTK
chat under the same PID. Wayland and detected accessibility settings use
the GTK welcome screen.

Five alternating pairs on the i7-1195G7 with KWin/X11 compared Release IK
builds against `644b9e5`. Each sample came from `/proc/PID/smaps_rollup`
three seconds after launch, with the chooser unopened. Values are medians
in MiB.

| Metric | GTK reference | X11 welcome |
| --- | ---: | ---: |
| Resident set size (RSS) | 33.36 | 2.75 |
| Proportional set size (PSS) | 17.21 | 0.42 |
| Private resident pages | 13.16 | 0.38 |

RSS fell by 91.8%. The reference ranged from 33.15 to 33.42 MiB and the
updated build ranged from 2.70 to 2.75 MiB. The launcher had one thread
and no GTK, inference engine or GGUF mapped. In an Xvfb/Metacity test
its RSS went from 2.71 to 2.77 MiB after opening and canceling the chooser.
The test also covered mouse and keyboard activation, loading a model from
a path with spaces, getting a reply and closing the launcher with the
chooser open. A headless Wayland run confirmed that GTK mapped its
welcome window through the Wayland compositor.

Two additional five-pair trials compared linker variants on the same X11
desktop using the same sampling protocol. Statically linking Xlib and
its X11 dependencies reduced median RSS from 2.69 to 2.40 MiB but raised
PSS from 0.41 to 0.68 MiB. Linking the entire launcher statically reduced
RSS from 2.71 to 1.60 MiB and raised PSS from 0.41 to 1.59 MiB. Keep the
dynamically linked X11 launcher for its lower proportional memory cost
and 27 KiB executable. The static trial executables were 1.1 and 2.1 MiB.

#### X11 idle memory with an AT-SPI bus

After restarting the desktop AT-SPI service, its X11 property sent the
launcher to GTK even though both `IsEnabled` and `ScreenReaderEnabled`
were false. The launcher now checks those flags in a short-lived
companion process. Keep this change. GTK opens when accessibility is
active, explicitly requested, or the status check fails.

Five alternating pairs on the i7-1195G7 with KWin/X11 compared Release IK
builds immediately before and after this change, with the service running
and both flags false. Each sample came from `/proc/PID/smaps_rollup`
three seconds after launch, before opening the chooser. Medians are in MiB.

| Metric | Before | After |
| --- | ---: | ---: |
| RSS | 33.50 | 2.77 |
| PSS | 14.30 | 0.34 |
| Private resident pages | 11.05 | 0.28 |

RSS ranged from 33.34 to 33.68 MiB before and 2.75 to 2.82 MiB after.
The updated launcher had no child process or GTK mapping when sampled.
An isolated Xvfb test verified GTK startup with either accessibility flag
enabled and with the explicit GTK override. Below 3 MiB RSS, the launcher
also opened and canceled the chooser, then handed off to GTK on selection.

#### X11 welcome resource sampling

Read the RSS line from `/proc/self/smaps_rollup` into a stack buffer and
format the RAM and CPU values with integer arithmetic. Redraw the resource
footer when its text changes. Keep these changes.

Five alternating pairs of Release IK launches on the i7-1195G7 under
KWin/X11 compared commit `b7e29d3` with the updated launcher. The AT-SPI
property was present. Each sample came from `/proc/PID/smaps_rollup` three
seconds after launch, before opening the chooser. No sample had a child
process, GTK, the engine module or a model loaded.

| Metric | Reference median (KiB) | Updated median (KiB) |
| --- | ---: | ---: |
| RSS | 2,832 | 2,804 |
| PSS | 346 | 355 |
| Private resident pages | 284 | 288 |

RSS ranged from 2,804 to 2,892 KiB on the reference and from 2,740 to
2,828 KiB on the updated build. Median RSS fell by 1%. The PSS and private
memory ranges overlapped. A separate exploratory trial replaced `snprintf`
with a small decimal formatter. In two runs per build at 1.4 seconds,
RSS was 2,728–2,752 KiB with `snprintf` and 2,736–2,804 KiB with the
formatter. Keep `snprintf`.

A Xephyr/Metacity smoke test covered keyboard activation and cancellation
of the chooser, closing the welcome window, and the explicit GTK override.

#### XCB welcome screen

The X11 launcher uses XCB for drawing, event handling and window manager
properties. It still uses the X server's fonts and asks for the current
key mapping on keyboard activation. Keep the dynamically linked XCB launcher.

Five alternating pairs of Release IK launches on the i7-1195G7 under
KWin/X11 compared Xlib with the resource sampling change above against XCB.
The AT-SPI property was present and both flags were false. Each sample came
from `/proc/PID/smaps_rollup` three seconds after launch, before opening the
chooser. No sample had a child process, GTK, the engine module or a model
loaded.

| Metric | Xlib median (KiB) | XCB median (KiB) |
| --- | ---: | ---: |
| RSS | 2,776 | 2,236 |
| PSS | 347 | 264 |
| Private resident pages | 284 | 216 |

RSS fell by 19.5%. It ranged from 2,748 to 2,820 KiB with Xlib and from
2,228 to 2,240 KiB with XCB.

Three further alternating pairs compared dynamic XCB with a fully static
prototype built with `-Os`, section garbage collection and glibc. Static
linking lowered median RSS from 2,240 to 1,056 KiB and raised median PSS
from 274 to 1,052 KiB. The static executable was 1.04 MiB. Keep the
26 KiB dynamic executable for its lower proportional and private memory.

Xephyr/Metacity checks covered mouse and keyboard activation, cancellation,
selection of a GGUF path with spaces, GTK handoff under the same PID,
engine module loading and window-manager close. An isolated session bus
verified GTK startup with each accessibility flag enabled. The Xlib and
XCB welcome screenshots were pixel-identical above the resource footer.

#### Static XCB and musl welcome screen

In an exploratory idle sample of the dynamic XCB launcher, glibc
accounted for 1,536 KiB of RSS and its loader for 232 KiB. Build the same
welcome code with musl and static XCB, Xau and Xdmcp. Compile with size optimization and
separate sections so the linker can discard unused code. Keep the
position-independent static build as the `MINI_X11_MUSL` option. The
standard build continues to use the system XCB library.

Five alternating pairs of Release IK launches on the i7-1195G7 under
KWin/X11 compared the dynamic launcher from `2918bf5` with the CMake musl
build. Samples came from `/proc/PID/smaps_rollup` three seconds after
launch, before opening the model chooser. The AT-SPI property was present.
No sample had a child process, GTK, the engine module or a model loaded.

| Metric | Dynamic median (KiB) | Static musl median (KiB) |
| --- | ---: | ---: |
| RSS | 2,236 | 188 |
| PSS | 270 | 184 |
| Private resident pages | 216 | 184 |

RSS fell by 91.6% and ranged from 184 to 188 KiB with musl. The stripped
launcher grew from 26 to 122 KiB on disk. A position-dependent musl
prototype reached 180 KiB RSS. Keep static PIE so the kernel can load
the executable at a randomized address.

Xephyr/Metacity checks covered keyboard and mouse activation, canceling
the chooser, selecting a GGUF path with spaces, GTK handoff under the same
PID, engine module loading, window-manager close and both AT-SPI flags.
A separate Xephyr run verified a display that required an Xauthority
cookie.

### GTK startup without a model

The welcome screen defers the transcript, composer, inference worker and
engine module until a GGUF file is selected. The window manager draws the
title bar, so GTK avoids loading the desktop theme's SVG title buttons on
this X11 session. Keep these changes and the native file chooser.

On the i7-1195G7 under KWin/X11, five alternating pairs compared a Release
IK build of `f75fe98` with the updated build. Each sample came from
`/proc/PID/smaps_rollup` three seconds after launching a fresh window,
before opening the chooser. Results are medians in MiB.

| Metric | Reference | Updated |
| --- | ---: | ---: |
| Resident set size (RSS) | 45.6 | 33.4 |
| Proportional set size (PSS) | 15.4 | 9.5 |
| Private resident pages | 9.7 | 6.4 |

RSS fell by 26.7%. The reference ranged from 45.4 to 45.7 MiB and the
updated build ranged from 33.4 to 33.5 MiB. The updated process had no
engine module, GGUF or SVG loader mapped at startup. In a separate paired
check, after opening and canceling the in-process GTK file chooser, RSS
was 49.8 MiB on the reference and 47.5 MiB on the updated build. GTK had
loaded the SVG loader and retained chooser resources in that session.
With `GTK_USE_PORTAL=1`, the updated build reached 44.9 MiB after canceling
KDE's portal dialog. Keep the desktop's choice of dialog backend.

Three paired benchmark runs used the Bonsai 2 2B PQ2_0 GGUF, four workers,
a 4,096-token context and 192 greedy tokens on the Mars prompt. All outputs
matched. Decode ranged from 21.36 to 29.04 tok/s on the reference and
22.77 to 28.38 tok/s on the updated build, with medians of 27.92 and 28.29
tok/s. Median first-token time went from 0.47 to 0.53 s. A separate GTK
test loaded the five local GGUFs and exercised the queue during loading,
context reuse, model switching, stopping generation and starting a new chat.

### Local model selection

The GTK file chooser and terminal path replace automatic discovery of the
project's Bonsai 2 2B file. Both benchmark executables link the same IK inference
engine. The reference is commit `efa8b1a` and the updated build includes model
selection. Each comparison used Release builds on the i7-1195G7 with four
workers, a 4,096-token context and the greedy Mars prompt from the
[benchmark guide](benchmarking.md). Runs alternated the build order using the
same local GGUF. The token counts below are the requested and actual lengths
for each run.

| GGUF | Tokens | Pairs | Reference tok/s, median (range) | Updated tok/s, median (range) | Median first token (s), before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.5 0.8B M-TS Q4_K_M | 64 | 3 | 29.88 (29.06–30.30) | 29.58 (29.12–30.45) | 0.32 → 0.31 |
| Ternary Bonsai 2 2B PQ2_0 | 192 | 5 | 28.96 (28.03–29.29) | 28.63 (27.49–29.01) | 0.48 → 0.47 |
| Ternary Bonsai 2 4B PQ2_0 | 64 | 3 | 11.23 (11.01–11.31) | 11.16 (11.13–11.37) | 1.28 → 1.23 |
| Ternary Bonsai 2 9B PQ2_0 | 64 | 3 | 6.14 (6.01–6.22) | 6.16 (6.13–6.21) | 2.83 → 2.84 |
| Ternary Bonsai 2.5 27B PTQ1_0 | 32 | 3 | 1.73 (1.73–1.75) | 1.73 (1.73–1.75) | 10.57 → 10.52 |

All 17 pairs produced identical text and token counts. The measured
throughput ranges overlapped for each model. The GTK chat opened all five
files in one session and generated two replies per model, reusing a detail
from the first turn in the second. The Prism terminal build completed the
same two-turn check for all five files, alternating between standard input
and `MINI_MODEL` for the model path. In a GTK switch from the 27B model to
Qwen, process RSS went from 6,451 to 642 MiB after the new model was ready.
Keep the model selector and the existing decode path.

### Striped output projection and five-row verification

On the i7-1195G7, each trial used four workers, a 4,096-token context and
interleaved runs against the indicated reference. The starting build
(`b7e7fbe`) reached 28.38 tok/s in three initial greedy Mars runs. A separate
96-token smoke run reached 54.65 tok/s on the same binary, so the comparisons
below use the references measured alongside each variant.

| Trial | Workload | Runs per build | Reference | Trial |
| --- | --- | ---: | ---: | ---: |
| Store the two shortlist passes in separate streams | Mars, 384 tokens | 4 | 28.75 tok/s | 28.93 tok/s |
| Same split layout | French page cache, 192 tokens, seed 2026 | 4 | 28.75 tok/s | 29.22 tok/s |
| Three passes with a quarter-width first pass | Mars, 384 tokens | 4 | 28.75 tok/s | 30.02 tok/s |
| Same cascade | French page cache, 192 tokens, seed 2026 | 4 | 28.75 tok/s | 28.92 tok/s |
| Split layout with prefetch across consecutive groups | Mars, 192 tokens | 3 | 28.76 tok/s | 29.46 tok/s |
| Same prefetch layout | French page cache, 192 tokens, seed 2026 | 3 | 28.54 tok/s | 28.73 tok/s |
| Block-major prefix stripes of 32 groups | Mars, 192 tokens | 3 | 28.76 tok/s | 29.71 tok/s |
| Same stripes | French page cache, 192 tokens, seed 2026 | 3 | 28.54 tok/s | 29.31 tok/s |
| Save each recurrent step and restore directly | Repeat a sentence, 139 tokens | 4 | 56.21 tok/s | 53.30 tok/s |
| Same direct restore | Copy lines with different city names, 224 tokens | 4 | 44.59 tok/s | 46.14 tok/s |
| Verify five rows in groups of three and two | Repeat a sentence, 139 tokens | 4 | 56.21 tok/s | 60.47 tok/s |
| Same grouped verification | Copy lines with different city names, 224 tokens | 4 | 44.59 tok/s | 47.95 tok/s |

The verification and restore trials used the split layout as their reference.
Direct restore added about 23 MiB to the measured peak RSS. The cascade kept
half the ordinary groups after the quarter-width pass and changed the seeded
French output. All other trial outputs matched their references. The final
build keeps the striped layout and grouped verification. The split and
prefetch layouts were intermediate variants. The cascade was dropped
after the seeded divergence, and direct restore was dropped after the mixed
throughput results and higher memory usage.

Three further pairs per workload compared the combined build with `b7e7fbe`. Each
comparison produced identical text and token counts. Peak RSS medians
differed by less than 1 MiB across the four workloads.

| Workload | Tokens | Reference | Final | Median first-token time |
| --- | ---: | ---: | ---: | ---: |
| Mars story, greedy | 384 | 28.54 tok/s | 29.27 tok/s | 0.48 to 0.48 s |
| French page cache, seed 2026 | 192 | 28.44 tok/s | 29.33 tok/s | 0.47 to 0.47 s |
| Repeat a sentence, greedy | 139 | 53.22 tok/s | 60.67 tok/s | 0.44 to 0.45 s |
| Copy lines with different city names, greedy | 224 | 43.66 tok/s | 48.27 tok/s | 1.64 to 1.69 s |

SHA-256 checksums matched for all 144 sampled logit rows in separate checks
on the sentence repetition with four workers and a seeded French explanation
with three workers. A conversation smoke test covered context reuse, stopping
generation, resuming the conversation and resetting the context.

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
on those short trajectories. The default shortlist uses the eight-block prefix. The six-block prefix was
discarded after the earlier divergences. Longer generations can diverge.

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

To repeat the comparison, point `baseline` at a saved benchmark-compatible binary from before
prompt lookup became the default and run it with its ordinary settings.

```sh
binary=build-gtk-verified/mini-inference-bench
baseline=/path/to/pre-prompt-lookup/mini-inference-bench
python3 tools/bench_decode.py "$binary" --reference "$baseline" \
  --model "/path/to/Ternary-Bonsai-2-2B-PQ2_0.gguf" \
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

### Four-worker decode, compact QKV and memory bandwidth

For the eight-cache-line prefetch and four-worker barrier in `577a081`,
five pairs of 384-token runs on the i7-1195G7 produced identical text.
Median throughput rose from **51.92 to 53.79 tok/s (+3.6%)** against
`cd4a218`. The ranges were 51.59–53.16 and 53.60–54.71 tok/s. Median time
to first token went from 0.36 to 0.37 s.

In the preceding comparison, `cd4a218` enabled compact recurrent QKV and
preserved the three-worker Flash Attention reduction order in a four-worker
graph. Median throughput rose from **49.00 to 51.94 tok/s (+6.0%)** and
median time to first token fell from 0.41 to 0.36 s. The reference used the
kernels from `87f4f37` and three workers. Both builds used the same PQ2_0
GGUF, system prompt, 4,096-token context and greedy Mars prompt from the
[benchmark guide](benchmarking.md). Five interleaved runs per build
generated the same 384 tokens.

A separate 1,024-token run per version produced identical text at 48.24
tok/s on the reference and 51.24 tok/s on the current build.

Across seven prompts, including a prompt longer than one prefill batch, the
reference and current build produced identical output in greedy mode and with
seed 2026. All 1,616 sampled token IDs and full-vocabulary logit checksums
matched with the same system prompt.

The compact kernel prefetches eight cache lines ahead. The four-worker Linux
x86-64 decode path publishes each worker's barrier arrival on a separate cache
line. Experiments also covered larger tiles, three-trit lookup tables, GFNI
sign correction, shared activation tables and multiple prefetch distances.
The three-trit layout reached 50.72 tok/s versus 52.06 for its reference
and was discarded. Individual timings for the other exploratory variants
are unavailable in the project record.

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

### Initial CPU, GPU and memory measurements

The initial project notes reported 21.5 to 45.1 tok/s median on the
i7-1195G7. The comparison protocol is unavailable. Treat that figure as
historical context.

In a separate 16-token IK run on the same CPU, increasing the context from
1,024 to 4,096 tokens added about 36 MiB of peak RSS. The chat uses 4,096
tokens of context.

The historical `--low-memory` option referenced in this record belonged to
older builds. Current Prism builds use mapped weights and disable extra weight
buffers by default.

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
