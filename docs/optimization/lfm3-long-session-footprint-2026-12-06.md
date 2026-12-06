# CPU module size and long terminal sessions

The Release build links the built-in CPU device and omits the generic
backend discovery and tensor-parallel device paths. The CPU dispatcher
excludes 40 training, vision and other model families' sequence operators.
LFM3 retains its dense and sliding attention, short convolution, and
quantized projections.

The terminal keeps a compact index of offsets into the transcript text.
It indexes newly streamed bytes and draws the visible rows directly.
Editing the input can reuse the visible transcript. Changing the terminal
width rebuilds the line index.

A completed reply near the context limit shows a warning. A context
reset leaves a marker on the turn where it occurred, including when a
question was queued. The engine starts with a fresh context at rollover.

A separate probe estimated the cost of replay by adding 1,143 bytes of
prior dialogue to a new question at a capacity of 4,096 tokens. The
warm-model TTFT rose by a median 930 ms over five alternating pairs.
The implementation keeps the rollover turn's prefill limited to the
new question and the system prompt.

## Installed files

The reference was commit `65b1274`. Both versions used GCC 13.3 Release
on Linux x86-64 on a Core i7-1195G7. The table excludes the GGUF and the
separate benchmark executable.

| File | Reference | Candidate |
| --- | ---: | ---: |
| `LFM3ngine` | 3,256 B | 3,256 B |
| `LFM3ngine-chat` | 43,216 B | 43,216 B |
| `LFM3ngine-engine.so` | 3,477,568 B | 3,231,616 B |
| Total | 3,524,040 B | 3,278,088 B |

The shipped files are 245,952 bytes smaller, a reduction of 7.0%.
Disabling the repacking backend passed the output comparisons and saved
a further 303,328 bytes. It was dropped after short-reply decode was
about 1% slower in repeated comparisons.

## Inference

The benchmarks used the same warm LFM3 1.7B Q4_K_M GGUF, four physical
cores (`taskset -c 0-3`), seed 2026 and the normal sampler. Five pairs
alternated execution order. Each pair kept the prompt, context capacity
and reply cap fixed. The table gives median decode rates and paired
differences in time from process start to the first streamed bytes.
The benchmark reports the follow-up TTFT from the start of that turn.

| Case | Context capacity | Occupied at first sample | Reply cap | Decode, tok/s reference → candidate | Paired decode change | First output, paired difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cartographer scene | 4,096 | 117 | 144 | 30.80 → 30.87 | +0.06% | +1.3 ms |
| Linux page cache | 32,000 | 130 | 144 | 31.05 → 30.87 | +0.13% | +0.4 ms |
| Python LRU cache | 32,000 | 108 | 128 | 30.98 → 31.05 | 0.00% | −2.4 ms |
| LRU cache follow-up | 32,000 | Up to 265 | 128 | 30.76 → 30.77 | −0.42% | 170 → 170 ms TTFT |
| Hard and symbolic links | 32,000 | 110 | 48 | 31.28 → 31.28 | −0.10% | +0.6 ms |

All replies matched. Peak RSS medians differed by less than 1 MiB.

A separate 12-round short-reply test rotated the reference, the retained
build and the build with repacking disabled through all six run orders.
The paired median decode changes from the reference were −0.72% for the
retained build and −0.83% with repacking disabled. Process wall time
changed by −0.38% and +0.74% respectively. An earlier 12-round test put
the retained build at +0.63% on the same reply. Outputs matched across
all three builds.

A separate PTY test timed a short question from the welcome screen to
the first visible word. Across 12 alternating pairs, the two medians
were 623.5 and 624.0 ms. The median paired change was −3.5 ms, with a
range of −26 to +40 ms.

A short JSON grammar used an 8,192-token capacity, 111 occupied positions
before the first sample, and a 96-token reply cap. Five pairs with the
shortlist and five with full logits produced identical replies. Median
decode was 31.20 → 30.91 and 26.87 → 27.58 tok/s, respectively. Full-logit
runs had wider timing variation, with paired changes from −42% to +33%.

One completed pair on the retained build used a question with 38,000
characters of engineering notes, then a short follow-up. The notes used
the first 38,000 characters of the four-thread decode, net decode, Q8 tile size, throughput campaign,
and CPU follow-up reports concatenated in that order. Both turns used a
32,000-token Q8_0 context capacity and a 112-token reply cap. The first
turn occupied 10,657 tokens before the first sample, and the follow-up
used up to 10,795. Decode measured 25.92 → 26.17 and 24.52 → 25.48 tok/s,
with a first-output time of 53.99 → 51.54 s and a follow-up TTFT of
0.62 → 0.61 s. Both turns matched byte for byte. The single pair gives
a functional check at this length and limited precision for timing.

Three earlier pairs with repacking disabled produced identical output.
Their median rates were 27.38 → 27.49 and 27.10 → 27.24 tok/s. The
first-output change ranged from −21 to +96 ms around 48.7 s, and the
follow-up TTFT measured 0.57 s with either build.

## Terminal rendering

An isolated ncurses run rendered 23 turns and streamed a 4,191-byte
response from LFM3 1.7B Q4_K_M in 12-byte updates. The transcript
contained natural-language engineering notes. The reported CPU time is
for the UI thread, and anonymous PSS comes from `smaps_rollup` at the
end of streaming. These are medians over seven alternating pairs
at each width, with 24 terminal rows and one pinned core.

| Metric | 50 columns, reference → candidate | 100 columns, reference → candidate |
| --- | ---: | ---: |
| Anonymous PSS after streaming | 5,212 → 528 KiB | 8,276 → 612 KiB |
| CPU for streaming | 24.19 → 4.48 ms | 26.64 → 5.09 ms |
| CPU for 300 input redraws | 3.11 → 1.44 ms | 4.82 → 1.64 ms |
| CPU for 60 jumps in scrollback | 2.32 → 3.11 ms | 3.21 → 4.20 ms |

Random scrollback jumps decode the new rows from text. In the 100-column
test the added CPU time was about 0.02 ms per jump. Routine streaming and
editing redrew fewer transcript rows and used less memory.

The transcript test covered more than 4,096 wrapped rows, split UTF-8
characters, tabs, help and resizing. A PTY session with the real GGUF
forced rollover at 256 tokens and verified that the marker remained
visible after toggling status and resizing. The warning was also visible
at 32 columns. The same session exercised `/new` and `/unload`.
