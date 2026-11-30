# Kinetic 0.1.1 versus the LFM3ngine CPU backend

The current backend was kept. On the short conversations, Kinetic with RAD-1
decoded 9.9% more slowly, took 0.35 s longer to produce the first visible
token after launch, and used 164 MiB more peak resident memory.

## Short conversations

Each scenario reports the median of three two-turn conversations. The pooled
column gives the median and range across all nine conversations per engine.
All 54 replies reached the 96-token budget.

| Engine | Story, tok/s | Linux, tok/s | Code, tok/s | Pooled, tok/s |
| --- | ---: | ---: | ---: | ---: |
| LFM3ngine | 27.14 | 27.10 | 27.16 | 27.14 (26.25–27.23) |
| Kinetic with RAD-1 | 24.39 | 25.16 | 24.46 | 24.46 (22.16–25.63) |
| Kinetic without RAD-1 | 24.24 | 24.15 | 24.26 | 24.23 (24.14–24.53) |

| Engine | Launch to first token | Follow-up to first token | Peak RSS | Total wall time |
| --- | ---: | ---: | ---: | ---: |
| LFM3ngine | 0.70 s | 0.25 s | 1,124.6 MiB | 8.03 s |
| Kinetic with RAD-1 | 1.05 s | 0.98 s | 1,289.1 MiB | 9.83 s |
| Kinetic without RAD-1 | 1.07 s | 0.95 s | 1,289.1 MiB | 9.89 s |

The slowest LFM3ngine conversation had higher throughput than the fastest Kinetic
conversation in this four-thread comparison. The engines' built-in decode
rates agreed with the stdout measurements to within 0.31 tok/s.

## Kinetic thread and memory settings

One screening run per configuration used the same two-turn story. LFM3ngine
reached 27.22 tok/s with four threads in this pass. All Kinetic runs kept
RAD-1 enabled.

| Kinetic threads | 2 | 3 | 4 | 5 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode, tok/s | 16.73 | 21.32 | 24.34 | 24.70 | 25.01 | 23.89 |

With four threads and Shortlist and disk-backed Warm Start disabled,
Kinetic reached 24.51 tok/s at 1,140.1 MiB peak RSS. Its first turn started
streaming in 1.08 s and its follow-up in 0.27 s. LFM3ngine reached both in
0.70 s and 0.24 s and peaked at 1,124.4 MiB in the same screen.

## Longer input

Two alternating pairs used a two-turn conversation with the project guides
as input. All replies reached 192 tokens. Kinetic used six threads, the
fastest setting in the story screen, with RAD-1 and Shortlist enabled. LFM3ngine
used four threads. Kinetic logged 1,957 new input tokens on the first turn
and 60 on the follow-up.

| Metric | LFM3ngine | Kinetic |
| --- | ---: | ---: |
| Conversation decode, tok/s | 26.12 | 24.01 |
| First reply decode, tok/s | 26.05 | 25.95 |
| Follow-up decode, tok/s | 26.18 | 22.35 |
| Launch to first token | 8.28 s | 13.03 s |
| Follow-up to first token | 0.44 s | 1.09 s |
| Peak RSS | 1,199.9 MiB | 1,529.9 MiB |
| Total wall time | 23.43 s | 30.10 s |

## Test conditions

Tests ran offline on an Intel Core i7-1195G7 with four physical cores and eight
logical CPUs, Linux 6.8.0-147 x86-64, and the `intel_pstate` governor set to
`powersave` with `balance_performance` energy preference. Both engines opened
the same 1,099,627,808-byte `LFM3-1.7B-Q4_K_M.gguf` from a warm Linux page
cache. LFM3ngine was built from `1538b48` in native GCC 13.3 Release mode,
using the bundled llama.cpp b11960 CPU backend. The Kinetic Linux x86-64 CPU
archive matched the SHA-256 published by GitHub.
[Kinetic v0.1.1 release](https://github.com/Veloresearch/kinetic/releases/tag/v0.1.1)

Each process handled two consecutive turns with a 4,096-token context, the
same system prompt from `src/engine.c`, seed 2026, temperature 0.1, top-k 50,
and a repetition penalty of 1.1. Each conversation started with a new process.
Kinetic's cache directory was fresh for each process. Its logs show 121–126
new prompt tokens on the first turn and 37–55 on the follow-up across the short
workloads, consistent with reusing the conversation prefix. Kinetic used the
GGUF chat template and LFM3ngine used its LFM3 ChatML assembly. Random sampling and
inference details can differ across engines, and the generated text differed.

The short comparison rotated the order of the engines and the three scenarios
across three trials per combination. Both engines used four threads and a
96-token answer budget. Kinetic kept Shortlist enabled and was tested both
with and without RAD-1 speculation. Zero Wait was disabled and the prompts
were piped into `kinetic chat`. LFM3ngine used `LFM3ngine-bench`.

For decode throughput, the harness timed the interval from the first to the
last visible output chunk on stdout and divided the token count minus one by
that interval. Conversation throughput combines the two decode intervals.
The first-turn latency includes process launch and loading on both engines.
Follow-up latency uses LFM3ngine's internal prompt-to-first-token timer and
Kinetic's time from sending the prompt to receiving the first nonblank text.
GNU `time` measured peak process RSS, including resident pages of the mapped
GGUF. The test covered Linux x86-64, the Linux platform listed by Kinetic.
[Kinetic installation guide](https://veloresearch.github.io/kinetic/install.html)

## Prompts

The Linux prompts below are English translations. The benchmark used French wording.

| Scenario | First turn | Follow-up |
| --- | --- | --- |
| Story | Write the opening scene of a short story set in a greenhouse on Mars. A young technician hears an unexpected sound outside during a dust storm. Use sensory details and dialogue. | Continue the scene in prose. The technician investigates the sound and discovers a clue that changes what she thinks is happening. |
| Linux | Explain in French how the Linux page cache works when a program rereads a file. Give a concrete example. | In the same example, what happens if the machine runs short of RAM and another program reads a file several gigabytes in size? Explain in two paragraphs. |
| Code | Write a small Python task queue backed by SQLite. Include the schema, enqueue and an atomic claim operation, and explain the transaction after the code. | Extend the design to recover tasks abandoned by crashed workers. Show the relevant schema change and Python code, and explain when a task can be retried. |

The longer input used this first question, followed by the contents of
[`docs/architecture.md`](../architecture.md) and [`docs/linux.md`](../linux.md)
with whitespace collapsed to spaces.

> Write a maintainer onboarding guide based on the following project documentation. Cover the build, model loading, terminal workflow and the lifecycle of an answer. Write in paragraphs, with specific commands and concrete details. Documentation:

The follow-up used the same conversation.

> Based on the same documentation, write a maintainer checklist for diagnosing a model that opens successfully but appears to stall during an interactive reply. Explain what to inspect, what normal behavior looks like, and how to reproduce with redirected input.

## Reproduce

Set `model` to the local GGUF, `system` to the text of the LFM3ngine system prompt,
and `first` and `second` to a pair of questions from the table. To measure
interactive follow-up latency, feed the second Kinetic question after its
first `tokens at` line arrives on stderr.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target LFM3ngine-bench --parallel 4
/usr/bin/time -f 'peak RSS %M KiB | wall %e s' \
  ./build/LFM3ngine-bench --model "$model" -t 4 -c 4096 -n 96 -s 2026 \
  -p "$first" -p "$second"

cache=$(mktemp -d)
printf '%s\n' "$first" "$second" | \
  HF_HUB_OFFLINE=1 /usr/bin/time -f 'peak RSS %M KiB | wall %e s' \
  kinetic chat "$model" --device cpu -t 4 -c 4096 -n 96 -s 2026 \
  --temp 0.1 --top-k 50 --top-p 1 --min-p 0 --repeat-penalty 1.1 \
  --system "$system" --reasoning off --no-update-check \
  --cache-dir "$cache" --off zero-wait
```

For the no-drafting trial, use `--off rad1,zero-wait`. The reported throughput
comes from timing stdout, so the built-in `tok/s` lines can differ slightly.
The lower-memory configuration uses `--off zero-wait,shortlist,warm-start`.
For the documentation input, set `-n 192` on both engines and use `-t 6`
for Kinetic.
