# LMCache-inspired LFM3 cache reuse

LMCache stores and reloads KV states between queries or between engines to avoid
recalculating a common prefix. The report also covers the separation of processing
prompt and decoding on separate workers. LFM3ngine already reuses the status of the
current conversation. The experiment involves reusing the same document between
independent sessions on a single CPU. [LMCache documentation](https://docs.lmcache.ai/index.html) · [Technical report LMCache](https://arxiv.org/abs/2510.09665)

The prototype uses the state capture APIs of llama.cpp in `LFM3ngine-bench`. LFM3
combines global attention, sliding-window attention and short convolutions. The capture
contains the attention caches and convolution state. Variants record the state of a
sequence or that of the entire context. Each file also contains the prefix tokens so the prototype can check them against each new prompt before restoring the state. Restoration also recovers
the position and history of the tokens used by the sampler. A variant compresses the
file with Zstandard level 1 and decompresses it before restoring the state. This choice takes
over the idea of compressing the stored states illustrated by CacheGen.
[CacheGen](https://arxiv.org/abs/2310.07240)

## Benchmark setup

- LFM3 1.7B Q4_K_M, Core i7-1195G7, 4 threads CPU, Linux 6.8.0-147, balanced power profile on mains power. Build Release native, GCC 13.3, llama.cpp b11960 provided by LFM3ngine.
  Base `f1d9567` with the local sampler present at the beginning of the trial.
- Three natural prompts per scenario, with seeds 2026, 711 and
  17. The instructions require operating guides, an explanation or a technical review
      based on the documentation of the repository. They operate a the same document prefix. Each generation is capped at 128 tokens and each passage opens a new
      engine. The order of backup variants by sequence is switched between prompts.
- The short budget of 4,096 tokens uses the F16 attention cache of the engine. The long
  budget of 8,192 tokens uses the Q8_0 cache. The capture occurs at a 512-token batch boundary to keep the same cuts of the prompt in comparisons.
- The decoding rate measures the intervals between the first token and the last token.
  The delay at the first token begins with the entry of `mini_generate`, after loading
  the GGUF, and includes the possible restoration. The response time sums up this delay
  and the decoding intervals. The peak RSS is measured by GNU time for the entire
  process.
- The GGUF file is warmed in the Linux page cache. The main measurements also use
  page cached state files. The SSD control only removes the state file with
  `posix_fadvise` and checks its absence with `mincore` before each trial. The support
  is a Micron 2210 NVMe.
- The identity of the responses is verified byte for byte for each set and each seed.
  This comparison checks whether the replies are reproducible.

## Restoration of a sequence

The values are medians of three passages. The throughput difference is calculated in relation
to the recalculation on the same demand and seed. The prompts contain 684 to 691 tokens
with the prefix of 512 and 4,749 to 4,752 tokens with the Prefix of 4,096.

| Prefix | Treatment | Decoding (tok/s) | Paired difference (tok/s) | First token (s) | Response (s) | Peak RSS (MiB) | Text identical to recalculation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Recomputing the prefix | 27.41 | — | 2.90 | 7.53 | 1,236 | — |
| 512 | Raw state | 27.17 | −0.12 | 0.92 | 5.59 | 1,199 | 0/3 |
| 512 | Zstandard state | 27.36 | −0.05 | 0.89 | 5.54 | 1,199 | 0/3 |
| 4,096 | Recomputing the prefix | 26.20 | — | 22.59 | 27.44 | 1,284 | — |
| 4,096 | Raw state | 26.19 | −0.12 | 3.62 | 8.47 | 1,264 | 0/3 |
| 4,096 | Zstandard state | 25.88 | −0.30 | 3.61 | 8.52 | 1,264 | 0/3 |

With the raw state, the first token arrives 1.98 s earlier for 512 tokens reused and
18.97 s earlier for 4,096 tokens reused. A 128 token response ends approximately 1.35×
and 3.24× faster. The matched decoding deviations on this series range from -0.55 to
+0.16 tok/s. The six responses obtained after decompression are identical to those of
the corresponding uncompressed restore.

## State file compression

| Prefix | Uncompressed file (MiB) | Zstandard file (MiB) | Space saved | Uncompressed restore from page cache (ms) | Zstandard restore from page cache (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 9.12 | 8.27 | 9.3 % | 3.2 | 12.5 |
| 4,096 | 27.50 | 25.05 | 8.9 % | 10.7 | 36.5 |

The control backup writes both files. It takes 22 ms at 512 tokens and 74 ms at 4,096
tokens in buffered writing. The compression itself takes 12 and 43 ms respectively.
Restore times include checking the prefix and copying to the engine state.

With a file of 4,096 tokens removed from the page cache, the median restoration from the
NVMe lasts 33.1 ms in raw and 51.0 ms in Zstandard on three tests per format. The first
token arrives in 3.62 and 3.63 s. This test includes the physical reading of the state file, with the GGUF kept in cache of pages.

## Capture the whole context

| Prefix | Treatment | Decoding (tok/s) | Paired difference (tok/s) | First token (s) | Response (s) | Peak RSS (MiB) | Text identical to recalculation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Raw context | 27.81 | +0.48 | 0.93 | 5.50 | 1,199 | 0/3 |
| 4,096 | Raw context | 26.07 | −0.17 | 3.66 | 8.53 | 1,280 | 0/3 |
| 4,096 | Context Zstandard | 26.21 | −0.04 | 3.70 | 8.56 | 1,281 | 0/3 |

The raw context occupies 11.62 MiB at 512 tokens and 47.47 MiB at 4,096 tokens. Sequence
capture removes cells already masked by the sliding-window. Capture of the entire
context preserves them. At restoration, the context API stores the occupied cells
contiguously and resets the writing head of the cache to zero.

## Size of KV cache during decoding

This series forces F16 or Q4_0 for keys and values in the prototype. The engine retains
its usual cores. The Q8_0 path benefits from the project's specialized kernels. Q4_0
takes the generic CPU path. The three formats reconstruct their own sequence state, then
each passage restores the prefix of 4,096 tokens before generating. Q4_0 is the key and
value format here. The GGUF weights remain in Q4_K_M in all passages.

| KV format | Decoding (tok/s) | Paired difference vs Q8_0 | First token (s) | Peak RSS (MiB) | Raw state (MiB) | Text identical to Q8_0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current Q8_0 | 26.09 | — | 3.59 | 1,264 | 27.50 | — |
| F16 | 25.42 | -0.75 tok/s (−2.9 per cent) | 3.66 | 1,294 | 51.18 | 0/3 |
| Q4_0 | 22.66 | -3.43 tok/s (−13.2%) | 7.82 | 1,248 | 14.88 | 0/3 |

Q4_0 saves 12.62 MiB on the raw file (46%) and about 16 MiB of peak RSS. The three
passages slow down. In the state creation transition, the first token reaches 39.87 s in
Q4_0, compared with 22.78 s in Q8_0 and 22.99 s in F16. The current Q8_0 setting is kept
for this context budget.

## Restoration with conservation of cache placement

The last prototype records the physical indices of the occupied cells and the writing
head of each attention cache. It restores the cells to the same clues. It thus retains
the order of reading the keys and attentive values after recovery, including in the
circular cache of the sliding-window. The experimental format remains linked to the
same engine, model and context parameters.

| Prefix | Recomputing the prefix decoding → cache (tok/s) | Paired difference (tok/s) | First token recalculation → cache (s) | Answer recalculation → cache (s) | Peak RSS recalculation → cache (MiB) | Text identical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 27.41 → 28.05 | +0.11 | 2.90 → 0.93 | 7.53 → 5.47 | 1,236 → 1,201 | 3/3 |
| 4,096 | 26.20 → 25.86 | −0.34 | 22.59 → 3.65 | 27.44 → 8.54 | 1,284 → 1,284 | 3/3 |

The matched variances range from -0.36 to +0.89 tok/s to 512 tokens and from -0.48 to
+0.09 tok/s, to 4,096 tokens. A new unrestored transition for the first set of each
budget reproduces the two reference outputs and ranges from +0.85 tok/s to 512, and from
-0.05 tok/s, respectively, to 4,096. The prototype's raw file occupies 11.63 and 47.50
MiB, respectively.

Since the NVMe, the prefix of 4,096 tokens is restored in 49.9 ms in the median,
compared with 19.9 ms when the file is cached. The first token arrives in 3.67 s and the
median throughput is 25.97 tok/s. The three outputs are identical to those of the
recalculation.

## Review

The prefix cache with placement retention saves almost 19 seconds before the first token
at 4,096 tokens reused. The full response time drops by 69% and the median peak RSS
remains at 1,284 MiB. Decoding measures vary from one to another. F16 and Q4_0 formats
slow down decoding compared to Q8_0 on this document. Zstandard gains about 9% of space
on measured sequence files and increases their restoration time, including since the
tested NVMe.

The benefit concerns sessions that resume a common prefix. The successive tricks of a
conversation already reuse the state in memory.

## Integration test removed

An intermediate version of the chat tested local restoration with integrity
verification, model identity and binary, and atomic replacement of the file. This
integration has been removed. The measures below document the trial.

The check uses the same instructions, seeds, limits, model and machine as the campaign.
It compares three pairs per budget with the application benchmark. The reference
passages disable the cache. The state file was created during a first separate passage.
The six pairs produce exactly the same text.

| Prefix | First token without → with the cache (s) | Response of 128 tokens (s) | Decoding (tok/s) | Paired difference (tok/s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 | 2.82 → 0.89 | 7.39 → 5.53 | 27.63 → 27.36 | −0.12 | 1,236 → 1,201 |
| 4,096 | 22.23 → 3.60 | 27.04 → 8.52 | 26.54 → 25.82 | −0.72 | 1,284 → 1,284 |

The file weighs 11.63 MiB at 512 tokens and 47.50 MiB at 4,096. The gain measured on the
long document comes from reading the avoided prompt. The throughput after the first token is
less than 0.55 to 0.83 tok/s in the three long pairs of this series. The persistent
cache was removed from the application.

The chat tests cover restarting, `/new`, continuation of a conversation, resumption in
ncurses terminal and return to normal calculation with a different context or corrupt
file. The terminal launch always differs the loading of the engine, GGUF and cache until
the first request. An additional F16 control reuses 2,048 tokens, from 11.30 to 3.45 s
before the first token, with the same 32 tokens generated.

The readings of this series and the integration tests are in
`/tmp/mini-prefix-integration.h5JL4u`.

## Reproduction of the original prototype

The source of the prototypes, exact instructions, outputs, JSONL measurements and the
diff of the original sampler are in `/tmp/mini-lmcache.ZgQ8vq`. The scripts use a native
Ninja build from the `f1d9567` base with the `sampler-start.patch` diff. Run commands
from a checkout of this database. The compilation of the prototype requires the headers
and the Zstandard library.

```sh
cmake --build build --target LFM3ngine-bench -j 4
study=/tmp/mini-lmcache.ZgQ8vq
python3 "$study/build_probe.py" "$study"
cp "$study/bench" "$study/bench-full"
python3 "$study/build_exact.py" "$study"
for phase in cache whole formats disk repeat exact exact-disk; do
  python3 "$study/run.py" "$phase" >"$study/$phase.jsonl" || break
done
python3 "$study/summarize.py"
```
