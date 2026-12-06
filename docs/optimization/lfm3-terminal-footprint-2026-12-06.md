# Terminal and engine footprint

The terminal blocks on input while idle. A nonblocking pipe wakes it when
the inference worker finishes a job or delivers the first token, and when
the process receives a resize or exit signal. The terminal continues to
sample resources and refresh streamed output during an active job.

On glibc, the terminal uses one allocator arena. After `/unload`, it joins
the worker, closes the engine module and trims the heap. The next question
creates a fresh worker and opens the saved model on demand. A failed model
load also releases the engine module after saving the diagnostic.

The tokenizer stores BPE merge spellings in one buffer and keeps merge
ranks in a contiguous hash table. The rank of the first occurrence of a
pair still wins. The GGUF key and tensor metadata tables are built at
compile time. Model memory creation dispatches directly to the LFM3
sliding-window and recurrent cache. These changes allow the linker to
remove cache implementations for other architectures. The terminal and
the model-loading files use `-Os` in Release builds.

## Test conditions

The reference was the working tree at the start of the experiment, including
the December 6 decode work in progress. Both builds used GCC 13.3 Release,
native CPU instructions, and the bundled llama.cpp b11960. Tests ran on a
Core i7-1195G7 with the LFM3 1.7B Q4_K_M GGUF warmed in the Linux page cache.
Benchmark runs used four inference threads pinned to CPUs 0–3 and seed 2026.

The decode benchmark alternated each pair's order between rounds. It used
five pairs for each short workload and four for the long-context workload.
The benchmark TTFT starts at prompt preparation and the process-to-first
output measurement also includes opening the model. The long workload used
the [four-thread decode report](lfm3-four-thread-decode-2026-12-06.md) as input
and asked for an engineering review, followed by an example experiment.
Peak RSS and process CPU time came from GNU `time`.

## Inference results

The table gives medians. Time from process start covers model loading and
the first generated output. Engine TTFT measures prompt preparation and
prefill, and is reported to the nearest 10 ms. For follow-ups, the CPU and
RSS columns cover the whole process.

| Workload | Decode, tok/s | Engine TTFT, s | Start to first output, s | Peak RSS, MiB | CPU, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arctic story, 4,096 context | 30.69 → 30.67 | 0.50 → 0.51 | 0.716 → 0.676 | 1,187.4 → 1,173.3 | 20.78 → 20.76 |
| Linux page cache, 32,000 context | 30.80 → 30.66 | 0.60 → 0.60 | 0.813 → 0.770 | 1,202.5 → 1,188.1 | 21.11 → 21.09 |
| Python LRU, 32,000 context | 30.96 → 31.11 | 0.45 → 0.47 | 0.668 → 0.636 | 1,200.3 → 1,186.1 | 35.47 → 35.45 |
| Python LRU follow-up | 30.90 → 30.69 | 0.17 → 0.17 | — | — | — |
| One-sentence hard-link explanation, 32,000 context | 31.25 → 31.28 | 0.46 → 0.46 | 0.665 → 0.637 | 1,198.1 → 1,183.8 | 7.19 → 7.14 |
| Engineering review, 32,000 context | 29.44 → 29.43 | 9.25 → 9.28 | 9.457 → 9.446 | 1,305.2 → 1,290.9 | 67.97 → 68.18 |
| Engineering review follow-up | 29.54 → 29.34 | 0.22 → 0.22 | — | — | — |

The short tests saved 14.1–14.4 MiB at peak and 28–43 ms from process start
to first output. The engine-only TTFT increased by 10 ms on the story and
20 ms on the first Python turn. Decode medians were within 0.7% of the
reference. Paired changes on the long follow-up ranged from −2.0% to +3.5%.
Replies matched byte for byte, including the output from an additional
8,192-context JSON test with a GBNF grammar.

## Terminal results

The interactive tests used a 24×80 `xterm-256color` pseudo-terminal with
`C.UTF-8`. Memory came from `/proc/PID/smaps_rollup`. For unloaded welcome
screens, Linux `/proc/PID/schedstat` measured CPU time and scheduled slices
over an eight-second idle interval. The tests also exercised Tab completion,
resize, queued questions, reset, failed model loading, successful unloading
and reopening, and cancellation during streaming. The ncurses-free build
also answered through redirected input and reopened the model after
`/unload`.

| Interactive RSS, MiB | Reference | Updated |
| --- | ---: | ---: |
| Welcome screen | 2.8 | 2.8 |
| After the model answered a short question | 1,199.6 | 1,185.6 |
| After `/unload` | 22.9 | 5.6 |

Proportional memory after unloading fell from 18.6 to 1.3 MiB. The large
gain comes from unmapping the engine and using a single glibc arena.
At the welcome screen the updated process recorded no additional CPU time
or scheduled slices in the eight-second interval. The reference added
1.4–1.5 ms of CPU time and seven slices per interval.

The time from typing a French capital-city question to displaying the first
word fell from a median of 755 to 626 ms across six alternating pairs. That
test used a 24×100 terminal and included model opening, prefill, and
the terminal's streaming update.

| Release file | Reference | Updated |
| --- | ---: | ---: |
| `LFM3ngine` | 47,312 bytes | 43,216 bytes |
| `LFM3ngine-engine.so` | 3,862,464 bytes | 3,477,568 bytes |
| Both files | 3,909,776 bytes | 3,520,784 bytes |

## Further size trial

Link-time optimization for llama.cpp and the engine shaved another 92 KiB.
The two short-reply pairs lost 3.0% and 5.6% decode throughput. Keep the
compile-time table changes and the narrower cache dispatch in the standard
Release build.

Compiling the generated model dispatch with `-O3` added 48 KiB. The two
long follow-ups measured 28.44 → 28.27 and 29.49 → 29.21 tok/s. The first
turn moved in opposite directions across the two pairs. Keep `-Os` on
this file.

## Reproduce

Build both targets in separate Release directories. Use `stat -c '%s %n'`
on the terminal and module, then run each benchmark pair with the same model,
affinity, seed and prompts.

```sh
taskset -c 0-3 /usr/bin/time -f 'RSS %M KiB, user %U s, system %S s' \
  ./build/LFM3ngine-bench --model "$model" --threads 4 --context 32000 \
  --seed 2026 --max-tokens 128 \
  --prompt 'Write a small Python LRU cache with a capacity parameter and explain its complexity.' \
  --prompt 'Show how to add a time-to-live per entry. Include a short example.'
```

In the terminal, read `smaps_rollup` at the welcome screen, after a short
reply, and after `/unload`. Compare the first and third fields of
`schedstat` between two readings taken eight seconds apart at the welcome
screen.
