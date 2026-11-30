# LFM3 resident memory and CPU use

The Linux CPU graph allocator can reuse a dead input of the split F32
SwiGLU operation. The existing layout and lifetime checks govern this
reuse. After prefill with at least 128 tokens and a batch capacity of at
least 128, the engine discards the physical pages of its anonymous graph
buffers. The same reclamation runs when the conversation is reset. The graph
keeps its virtual address range so the next computation can reuse it. The
logits, attention cache and convolution state use separate buffers.

The engine selects its thread budget automatically and scores the full
vocabulary using the original weights.

## Conditions

The reference binary included 512-token LFM3 prompt batches and predates
the memory reclamation changes above. All performance runs used
LFM3 1.7B Q4_K_M on a Core i7-1195G7 with a warm model file, a 4,096-token
F16 context, seed 2026 and the normal sampler. Both builds used native GCC
13.3 Release and llama.cpp b11960. The laptop was on AC with the balanced
profile and used file mapping for the weights. Runs alternated on the same
machine. GNU `time` measured user plus system CPU seconds. The CPU package
energy counter required elevated privileges on this system.

## Decode and CPU time

Each workload used two runs per configuration and 160 generated tokens per
run. Values are medians. The CPU measurement covers model loading, prefill,
generation and shutdown.

| Reply | Reference tok/s | Updated tok/s | Updated CPU seconds |
| --- | ---: | ---: | ---: |
| Cartographer story | 26.46 | 26.37 | 26.50 |
| Linux page-cache explanation | 26.11 | 26.39 | 26.40 |
| Python SQLite task queue | 26.86 | 27.30 | 25.36 |
| Aggregate | 26.47 | 26.68 | 26.08 |

The aggregate is the harmonic mean of the decode rates and the arithmetic
mean of CPU times. The memory changes preserved the reference's output at
the same seed.

## Larger prompts and follow-up turns

The medium prompt requested a maintainer-oriented summary of
[`docs/architecture.md`](../architecture.md). The long prompt asked for an
onboarding guide based on that document and [`docs/linux.md`](../linux.md).
The follow-up asked for a five-step checklist. The benchmark generated
64 tokens per turn and alternated two runs per configuration. Values are
medians. Peak RSS covers both turns.

| Prompt | First token, reference → updated | Peak RSS, reference → updated | First reply, reference → updated |
| --- | ---: | ---: | ---: |
| Architecture summary | 2.70 → 2.67 s | 1,190.1 → 1,171.9 MiB | 27.07 → 26.99 tok/s |
| Onboarding guide | 7.38 → 7.31 s | 1,214.7 → 1,195.9 MiB | 26.30 → 26.41 tok/s |

The updated engine reproduced both turns byte for byte. Linux launches
apply the memory changes automatically.

The terminal's resident memory was sampled from `/proc/PID/smaps_rollup`
during generation, after prefill of the guide request and the same two
documents. The reference used about 1,213 MiB, including 164 MiB of anonymous
memory. The updated build used about 1,149 MiB, including 100 MiB of
anonymous memory. This is about 64 MiB returned to Linux while the model
and conversation are still open. At the welcome screen, both builds
used about 3 MiB and had yet to map the model or inference module.
The interactive checks also covered stopping the answer and resetting
the conversation. After reset, RSS was 1,175.4 MiB with the reference and
1,110.3 MiB with the updated build.

## Other configurations

In the 96-token story screen, four workers took 16.85–16.87 CPU seconds
at 26.35–26.41 tok/s. Hybrid barriers tried blocking the four workers on
Linux futexes after 64, 256 or 1,024 pauses. Those variants gave 25.59,
25.83 and 26.25 tok/s with 16.85–17.07 CPU seconds. They were dropped.
Three workers with the existing static row schedule gave 25.33 tok/s.
Sharing the remaining rows increased that rate to 25.71 tok/s in the
screen. A later three-worker decode trial saved 19.8% of CPU time across
three short replies. Decode fell from 26.68 to 25.70 tok/s on those replies
and from 26.41 to 23.57 tok/s in the longer conversation. The three-worker
launch mode and its schedule changes were removed. Physical-core pinning
and changing software prefetch hints were also screened and dropped.

## Reproduce

The example prompt is an English translation of the original French wording.

```sh
cmake --build build --target LFM3ngine LFM3ngine-bench --parallel 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
prompt='Explain in French how Linux uses its page cache when a program repeatedly reads a file, then describe what changes when memory runs low.'
/usr/bin/time -f 'CPU %U + %S s | peak RSS %M KiB' \
  ./build/LFM3ngine-bench --model "$model" --context 4096 \
  --seed 2026 --max-tokens 160 --prompt "$prompt"
```
