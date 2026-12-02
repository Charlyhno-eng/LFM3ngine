# 10KILOMIND comparison and shared large pages

10KILOMIND reports 2.7 tok/s on a Raspberry Pi 4 once the retained experts are
resident. The author estimates 1,098 MiB of weights read per token and reports
the same throughput at 1.5 and 1.8 GHz. A separate memory-read probe is
consistent with a bandwidth limit on that board. The published measurements
do not include a same-board comparison with llama.cpp using the same weights.
[10KILOMIND measurements](https://github.com/Kwull/Kilomind/blob/main/docs/optimisation.md#speed)

## Application to LFM3ngine

| 10KILOMIND technique | Application to LFM3 1.7B Q4_K_M |
| --- | --- |
| Multiply directly from packed weights | GGML already computes Q4_K and Q6_K dot products from packed blocks and applies the scales during the calculation. The documented estimate for the optimized x86 path is about 0.95 GB of weight data per generated token. [CPU throughput campaign](lfm3-throughput-campaign-2026-11-30.md#internal-projections-and-vocabulary) |
| Cortex-A72 fallback for `SDOT` | Bundled GGML already uses widening NEON operations where `SDOT` is unavailable. LFM3ngine's specialized decode kernels, including its fast output projection, are enabled for x86-64. [Build configuration](../../CMakeLists.txt) |
| Reduce output projection traffic | The x86 path reads a 2-bit representation of the vocabulary matrix, then rescores up to 2,048 candidates with the original Q6_K weights. This approximate shortlist keeps the vocabulary intact and can change the selected token. [Fast output projection](lfm3-fast-output-2026-11-29.md) |
| Store KV in 8 bits and reuse reads across query heads | The compatible four-thread x86 path already groups query heads and selects Q8_0 for context budgets of at least 8,192. Q8_0 uses 34 bytes per 32 values, or 53.1% of the space of F16. End-to-end throughput depends on the attention kernel and how much history is occupied. [Linux usage](../linux.md) · [Long-context results](lfm3-attention-long-conversations-2026-11-30.md) |
| Keep 80 of 128 experts | LFM3 1.7B uses dense feed-forward layers, so there is no expert router to prune. The previous trial that skipped feed-forward activations degraded the layer output. [Feed-forward experiments](lfm3-cpu-ffn-memory-traffic-2026-11-27.md) |
| Process input between keystrokes and pack the executable | Incremental prefill can shorten the delay after Enter. Executable packing reduces the stored binary size. Steady-state generation measures the intervals after the first token. |

## Shared 2 MiB pages for weights

The earlier anonymous large-page prototype measured a 0.94% gain in the
harmonic mean of the three median decode rates, with a higher median duration
including model open. This trial uses the current engine and adds a control
with the same shared mapping and copy, backed by 4 KiB pages.
[Earlier large-page trial](lfm3-cpu-saturation-2026-11-28.md#results-with-large-pages)

The test ran revision `d996790`, native Release with GCC 13.3 and llama.cpp
b11960, on a Core i7-1195G7 under Linux 6.8.0-147 with AC power and the
`balance_performance` energy preference. Each trial used four inference
threads, Linux-managed affinity, the default 32,000-token chat budget and a
short initial history. `LFM3ngine-bench` generated up to 160 tokens with the
normal chat sampler from LFM3 1.7B Q4_K_M. The warm GGUF stayed the same in all
variants. Three prompts covered Linux page cache, a lighthouse story and a
Python/SQLite job queue. Each was run with seeds 2026 and 711. Each of the six
possible orders of the three mapping variants was used once.

A temporary `LD_PRELOAD` interposer replaced the GGUF's offset-zero mapping
with a 2 MiB-aligned shared `memfd` mapping. Both experimental variants copied
the full read-only file mapping into the `memfd` and unmapped the source.
The 4 KiB variant used `MADV_NOHUGEPAGE`. The 2 MiB variant requested
`MADV_HUGEPAGE`, then used `MADV_COLLAPSE` over the populated, aligned prefix
before marking the mapping read-only. Linux 6.8 on this machine was built with
`CONFIG_READ_ONLY_THP_FOR_FS` disabled. The host had no reserved 1 GiB huge
pages. [Linux huge-page documentation](https://docs.kernel.org/admin-guide/mm/transhuge.html)

During generation, `/proc/<pid>/smaps` reported 1,040 MiB of
`ShmemPmdMapped` in each 2 MiB run and zero in both controls. It reported
zero `FilePmdMapped` for the GGUF reference. Hardware TLB and memory traffic
counters were unavailable to the benchmark user.

| Weight mapping | Median decode, tok/s (range) | Median process wall time | Median peak RSS |
| --- | ---: | ---: | ---: |
| Original GGUF mapping | 32.89 (26.41–34.19) | 5.76 s | 1,202 MiB |
| Shared copy, 4 KiB | 33.51 (29.18–34.40) | 6.11 s | 2,164 MiB |
| Shared copy, 2 MiB | 32.97 (29.06–34.92) | 6.48 s | 2,164 MiB |

The paired median decode change with 2 MiB pages was +3.45% against the
original mapping (−9.15% to +10.03%) and +2.33% against the 4 KiB copy
(−14.23% to +12.66%). Four of six pairs improved in each comparison. Each
triplet produced 160 tokens and byte-identical text. Including model open
and process exit, the 2 MiB variant took 0.24–1.11 s longer than the original
mapping in all six pairs. Peak RSS includes the transient overlap of the
original file mapping and the copy. The prototype was dropped. These results
cover 2 MiB pages on the Intel host. The Pi 4 and its 1 GiB mappings would
require a separate hardware run.

## Reproduction

Build `LFM3ngine-bench` in native Release. Warm the GGUF in the page cache by
reading it once. Run the benchmark below for each prompt and seed, alternating
the order of the file-backed, 4 KiB and 2 MiB variants. The temporary
interposer, runner and raw timings from this session are in
`/tmp/lfm3-kilomind.TOMIpS`.

```sh
cmake --build build --target LFM3ngine-bench -j 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
prompt='Explique en détail comment Linux utilise le cache de pages. Compare les pages de fichiers et la mémoire anonyme avec des exemples concrets.'
/usr/bin/time -f '%e %M' ./build/LFM3ngine-bench --model "$model" \
  -t 4 -c 32000 -n 160 -s 2026 --report-every 64 -p "$prompt"
```

The other prompts were the following.

- Write a detailed science fiction story about a lighthouse keeper who hears a distress call from a ship that vanished decades ago. Develop the setting, characters, and dialogue.
- Design a Python and SQLite job queue for two concurrent workers. Include the schema and example code for claiming jobs, recovering after a crash, and retrying.

## Follow-up experiments on the Intel PC

The follow-up used LFM3 1.7B Q4_K_M and revision `d996790` on the same
Core i7-1195G7. The GCC 13.3 native Release binaries ran sequentially, with
four threads restricted to four distinct physical cores (`taskset -c 0-3`),
the warm GGUF and the default chat sampler. Each comparison paired an
experimental setting with an adjacent run using the reference setting.
The order reversed on the second prompt. Decode measures the intervals
after the first generated token. The brief prompts used the 32,000-token
chat budget with a Linux page-cache explanation and a lighthouse story,
up to 128 tokens per answer, and seeds 2026 and 711.

| Variant | Change tested |
| --- | --- |
| Ordered Q6_K rescoring | Mark the shortlisted candidates in a bitmap, then visit the original Q6_K rows in file order. Candidate scores and the shortlist stay the same. |
| Two-stage vocabulary scan | Read four of the eight 2-bit blocks per token during the first pass. Score all eight blocks for the best 4,096 candidates per worker, then use the existing Q6_K rescoring of the best 512 per worker. The first pass can remove a candidate that would score higher on all eight blocks. |
| Large pages for the 2-bit vocabulary projection | Allocate only the existing 64.5 MiB derived projection in aligned anonymous memory and collapse its populated 2 MiB ranges during initialization. The GGUF uses the original file mapping. |
| Weight cache-line prefetch | Prefetch two cache lines four quantization blocks ahead in the Q4_K and Q6_K row kernels, in addition to the current page prefetch. |
| Brief worker polling | Set GGML's polling level to 1 during the benchmark to test whether earlier worker wakeups improve token generation on Linux. |
| KV row prefetch | Prefetch two cache lines for keys and values eight positions ahead in the grouped Q8_0 decode kernel when a slice has at least 512 positions. |

For KV prefetch, each of two conversations used the first 20,000 characters
of earlier optimization reports, cut at a newline. The first combined the
CPU follow-up and throughput campaign. The second combined long-context
attention, prefill and short-chat reports. Both asked for a validation plan
and a concrete follow-up experiment. The context budget was 8,192 tokens,
with up to 128 tokens per answer. The order and seeds matched the short
tests. Scripts, the experimental source, and raw `*.jsonl` results are
available for this session in `/tmp/lfm3-pc-traffic.BMDKrS`.

In two checks on short prompts, the production executable and the control
setting of the instrumented executable produced identical text. The median
paired throughput difference was −0.22% for production relative to the
experimental control. The 2-bit large-page runs showed 64 MiB in
`AnonHugePages` during decode.

| Short-response screening variant | Reference → variant, median tok/s | Paired change (range) |
| --- | ---: | ---: |
| Ordered Q6_K rescoring | 28.64 → 30.67 | +7.34% (−1.53% to +16.21%) |
| Two-stage vocabulary scan | 29.46 → 28.06 | −4.62% (−6.60% to −2.65%) |
| Large pages for the 2-bit vocabulary projection | 27.32 → 28.24 | +3.52% (−0.42% to +7.45%) |
| Weight cache-line prefetch | 28.26 → 27.09 | −3.56% (−17.47% to +10.36%) |
| Brief worker polling | 30.25 → 29.85 | −1.24% (−6.30% to +3.82%) |

Each pair produced 128 tokens and byte-identical text. The two-stage scan
and worker polling were dropped after screening. The other three variants
moved to a confirmation series. Six prompts covered Linux page caching, a
lighthouse story, a Python and SQLite job queue, a C11 circular buffer,
rainwater collection and a watchmaker story. Each used a cap of 144 tokens.
Each prompt ran one order of the three variants, with a control run before
and after. The reported reference per prompt is the mean of those two
controls.

| Confirmed short-response variant | Reference → variant, median tok/s | Paired change (range) | Faster prompts |
| --- | ---: | ---: | ---: |
| Ordered Q6_K rescoring | 30.28 → 30.59 | +0.41% (−8.54% to +4.20%) | 4/6 |
| Large pages for the 2-bit vocabulary projection | 30.28 → 29.95 | −1.88% (−13.18% to +2.96%) | 2/6 |
| Weight cache-line prefetch | 30.28 → 30.93 | +0.76% (−8.80% to +5.74%) | 4/6 |

All six answers matched both controls byte for byte for each variant. The
median total process time changed by −0.03 s for ordered rescoring, +0.08 s
for large pages and −0.03 s for weight prefetch. Median peak RSS changes
were within 0.2 MiB. The two positive median decode changes were small and
the individual results varied in both directions. All three prototypes
were dropped after confirmation.

| Long conversation | First answer, reference → KV prefetch | Follow-up, reference → KV prefetch |
| --- | ---: | ---: |
| CPU throughput reports | 27.76 → 26.30 tok/s (−5.26%) | 27.05 → 25.97 tok/s (−3.99%) |
| Attention and prefill reports | 25.73 → 28.74 tok/s (+11.70%) | 27.87 → 28.43 tok/s (+2.01%) |

The paired median for KV prefetch was −0.99%. All four responses matched
byte for byte and peak RSS differed by less than 0.1 MiB. The elapsed time
for both turns increased by 0.63 s for the first conversation and decreased
by 1.26 s for the second. KV prefetch was dropped.
