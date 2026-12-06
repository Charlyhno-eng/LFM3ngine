# Fast vocabulary projection on one to three CPU threads

The engine now uses its two-bit vocabulary projection with one to four
threads on supported GCC x86-64 builds with AVX-512BW, AVX-512VL and VNNI.
Previously, one to three threads scored all 128,000 vocabulary rows directly
from the Q6_K output matrix. The fast path divides 2,048 candidate slots among
workers in proportion to their vocabulary ranges. It scores those candidates
and the end-of-generation tokens with the original matrix. Constrained requests
still use the existing GBNF recovery on a shortlist miss and can request full
logits. Model loading is deferred until the first question or model selection.

The two-bit weights use 64.5 MiB and are prepared on the first applicable
projection in each engine instance. The approximate shortlist can omit tokens
that the full projection would have considered.

## Benchmark setup

Linux, Core i7-1195G7, GCC 13.3 Release native, llama.cpp b11960 and an already
cached `LFM3-1.7B-Q4_K_M.gguf` of 1,099,627,808 bytes. Each process starts a
fresh engine with a 32,000-token budget. The worker count and CPU affinity match
between the reference snapshot and the final build. One to three workers use
CPUs 0 through the worker count minus one and an F16 attention cache. The
four-worker control uses CPUs 0–3 and a Q8_0 cache. The chat sampler uses seed
412. Decode throughput measures the intervals after the first token. Peak RSS
and elapsed time come from `/usr/bin/time`.

Short replies are capped at 225 tokens and cover a snowstorm story, Linux
memory reclaim and a C11 ring buffer. The Linux benchmark runs in reference,
candidate, candidate, reference order at two threads. Long conversations start
with 15,674 or 23,174 characters of engineering reports. A follow-up asks for a
checklist or handbook section using three facts introduced at the beginning of
the reports. Each long turn has a 160-token cap.

## Short replies

| Workload | Threads | Reference, tok/s | Current, tok/s | Gain | Total elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Snowstorm story | 1 | 15.31 | 16.74 | +9.34% | 16.14 → 15.29 s |
| Linux memory reclaim | 2 | 23.05 | 25.25 | +9.55% | 10.70 → 10.08 s |
| C11 ring buffer | 3 | 25.07 | 28.41 | +13.32% | 9.73 → 8.87 s |
| Linux memory reclaim, control | 4 | 29.67 | 29.45 | −0.74% | 8.34 → 8.41 s |

The two-thread rates are the harmonic means of the two equal-length runs in
each configuration. The reference runs measured 22.93 and 23.17 tok/s. The
current runs measured 25.20 and 25.30 tok/s. At one to three threads, the
first token arrived 0.16 to 0.38 s later and peak RSS increased 64–65 MiB.
All four short replies matched the reference byte for byte.

## Long conversations

| Report history | Threads | Turn | Reference, tok/s | Current, tok/s | Gain |
| --- | ---: | --- | ---: | ---: | ---: |
| 15,674 characters | 1 | Rollout strategy | 9.91 | 10.46 | +5.55% |
| 15,674 characters | 1 | Checklist follow-up | 9.78 | 10.30 | +5.32% |
| 15,674 characters | 2 | Rollout strategy | 16.34 | 17.27 | +5.69% |
| 15,674 characters | 2 | Checklist follow-up | 16.11 | 16.98 | +5.40% |
| 23,174 characters | 3 | Acceptance plan | 15.94 | 17.06 | +7.03% |
| 23,174 characters | 3 | Handbook follow-up | 15.63 | 16.59 | +6.14% |

Including model loading and prompt processing, total elapsed time went from
88.55 to 86.28 s at one thread, from 50.07 to 49.35 s at two threads and from
58.56 to 57.56 s at three threads. All three configurations reproduced the
reference text byte for byte. Their follow-up replies included the code,
threshold and date from the first prompt.

## Integration checks

The change is kept in the engine used by `LFM3ngine` and `LFM3ngine-bench`.
The chat launched without arguments and selected two workers from its CPU
affinity. At startup, `/status` showed 2.2 MiB of RSS with the model unloaded.
The first prompt led to a 6,485-token conversation. The chat recalled the
project name in the follow-up, reset the context to zero tokens with `/new`,
and answered a fresh question. With one, two and three workers, a GBNF rule
requiring `𝕏🚲` produced the same bytes with and without `--full-logits`.

## Brief replies in the chat

The normal chat was also launched with the reference and current engine
modules, using the default context and sampler, and asked to explain in one
sentence why the sky looks blue. At default CPU affinity, `/status` showed
four threads. The 35-token replies took 1.92 s in the reference run and
1.91–1.92 s in the two current runs, including startup and model loading.
With affinity restricted to CPUs 0 and 1, decode throughput rose from
23.24–23.41 to 25.41–25.59 tok/s. First-token latency rose from 0.65–0.66 s
to 0.85–0.86 s. The replies varied from 30 to 38 tokens with the chat's
unseeded sampler.

## Reproduce the short comparison

Build the reference and current benchmarks with the same compiler and use the
same local GGUF. For example, the two-thread Linux comparison uses the following
command with each benchmark path in turn.

```bash
taskset -c 0-1 "$benchmark" --model "$model" --threads 2 --context 32000 \
    --max-tokens 225 --seed 412 \
    --prompt 'Explain how Linux reclaims memory under pressure. Use a concrete example involving anonymous and file-backed pages.'
```

The raw benchmark outputs and binaries from this run are in
`/tmp/lfm3-gain.CuepAW`.
