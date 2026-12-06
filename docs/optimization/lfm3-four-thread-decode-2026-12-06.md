# Four-thread decode across context lengths

The reference is the working tree at the start of the comparison, based on
`f88971b` with the December 5 vocabulary and Q8_0 attention changes. Both
executables use the same LFM3 1.7B Q4_K_M GGUF, GCC 13.3 native Release, and
llama.cpp b11960. Tests use an i7-1195G7 on AC power with four workers pinned
to physical cores 0–3. The file is warm in the Linux page cache.

The workloads use the normal chat sampler and seed 412. Short requests cover
Linux memory reclaim, a C11 circular buffer and fiction. The medium and long
requests ask for a deployment handbook with approximately 9,800 and 41,800
characters of background reports respectively. Both get a checklist follow-up
in the same conversation. The default budget is 32,000 tokens with Q8_0 cache.
The F16 control has a 4,096-token budget. Decode rate excludes the first
token and includes sampling and streaming.

The initial 144-token reference runs measured 30.27 tok/s on the short
explanation, 28.43 on the medium opening turn and 27.24 on the long opening
turn. Later short reference runs reached about 31 tok/s. These are
reference measurements from different runs.

The screening alternates implementations in groups of 12 decoded token
intervals in the order reference, candidate, candidate, reference. Reversed
runs start with the candidate. A group of four gives a matched speed ratio
from the elapsed times. Whole-process trials alternate binaries under the
same conditions. The temporary sources, prompts, timings and transcripts
are in `/tmp/lfm3-decode.O47osq`.

## Projection and mapping trials

The projection microbenchmark sweeps the original Q4_K and Q6_K tensors
in layer order with four workers. It separates widths 2,048 and 7,680 so
that a result for one width can be checked in the complete chat. The
microbenchmark has no sampler or attention and is used only for screening.

| Candidate | Result | Decision |
| --- | --- | --- |
| Pack Q6_K integer intermediates from 32 to 16 bits before applying signed scales | Median within-reply change +0.10% on Linux and +0.48% on C11 in the initial pass. The unroll-two variant measured +0.20% and +0.33%. | Discarded |
| Read and unpack Q4_K metadata four blocks at a time | Median change −0.94% on Linux and +0.06% on C11. | Discarded |
| Align Q4_K activation tiles once per projection | The two aligned-load variants ranged from +0.02% to +0.39% on Linux and −0.38% to +0.91% on C11. | Discarded |
| Rearrange Q4_K weights into separate code and metadata arrays | Median change −1.11% and −3.66% on the two Linux runs, with peak RSS around 1,895 MiB against approximately 1,202 MiB for the reference. | Discarded |
| Read the GGUF directly into anonymous 4 KiB or 2 MiB pages | Linux decoded at 30.96 and 30.92 tok/s respectively, against bracketing runs at 31.19 and 31.15. C11 measured 30.89 and 31.70 against 30.90 and 31.06. The copy increased the Linux process wall time by at least 0.23 s. | Discarded |
| Populate the original file mapping at load | Linux reached 31.18 tok/s and C11 reached 31.22. The ranges above bracket the two measurements. | Discarded |

The Q4_K scale decoding, aligned cache-line streaming, software prefetch,
shared feed-forward activation and alternate output layouts also showed
mixed results in full replies. The Q8_0 stable-maximum tile kept the
floating-point accumulation order. Its initial paired mean was +0.31%
and +0.96% in the two long turns, and −0.18% and +0.23% in the medium turns.

## Scheduling and vocabulary trials

| Candidate | Median within-reply change on Linux memory | Median within-reply change on the C11 ring buffer |
| --- | ---: | ---: |
| Steal contiguous chunks of 128 rows from worker-local queues | +0.98% | −0.70% |
| Reserve one eighth of each worker's rows as stealable 64-row blocks | −0.15% | −0.68% |
| Replace the original barriers with acquire/release barriers | −0.54% | +0.40% |
| Use a two-round dissemination barrier | −0.41% | +0.34% |
| Change each worker's first row within its assigned block | +0.33%, −0.28% | +0.65%, −0.14% |
| Prefetch all cache lines of the next Q6_K candidate row | +0.54% | +0.67% |
| Recalculate two Q6_K candidates at once, with one shared activation load per block | +0.05% | +0.63% |

Prefetching the next candidate together with the stable-maximum attention
tile measured +1.20% and −1.11% on the two story runs. The combined
variant measured −0.34% and −2.97% in the two medium turns, and −1.89%
and −1.42% in the two long turns. The medium and long opening turns used
the default Q8_0 cache. The long opening turn ended at about 12,060 occupied
tokens, including the answer.

The vocabulary suffix-bound trial computed a conservative maximum from the
activation magnitudes and the stored two-bit scale. It skipped the final 256
weights in 2.61% of rows and the final two blocks in 0.0038%. A separate
variant split the bits into sign and residual. Bounding just the residual
skipped that part in 27.1% of rows for the final two blocks. Throughput was
30.04 tok/s against bracketing runs in the 30.03–30.11 range on the Linux
explanation. The variants kept the candidate ranking and were discarded.

## Warm-file bandwidth

The four-core scanner consumed the same memory-mapped GGUF in 12 passes per
trial, with four independent vector accumulators per worker. One stream per
worker reached 31.61–32.27 GB/s. Two streams per worker reached
27.17–27.47 GB/s, four reached 21.23–21.53 GB/s, and eight reached
17.52–17.94 GB/s. With one stream per worker and a non-temporal hint 4 KiB
ahead, the scanner reached 26.84–26.95 GB/s. The scan omits inference, reads
the same file pages and supplies a bandwidth reference for this machine.

At 31 tok/s, the existing estimate of 0.95 GB of weights read per token
implies about 29.5 GB/s of weight traffic. That is roughly 91–93% of the
one-stream scan rate, before allowing for cache hits or attention traffic.
[Weight inventory](lfm3-throughput-campaign-2026-11-30.md#internal-projections-and-vocabulary)

## Decode setup

The batch allocator already uses the chat's two sequence IDs. The check for
coupled sequences therefore makes four pair checks even though unified KV
storage supports up to 256 IDs. Guarding the check, limiting bookkeeping to
active sequences and skipping position generation for explicit positions
produced no consistent decode improvement.

The KV prototype skipped trial insertion and rollback when the next
single-token slot was empty. On the short explanation that step went from
7.67 to 1.11 µs per token. Filling the attention mask from contiguous cache
positions went from 3.43 to 1.53 µs in the same run. The combined batch and
KV prototype measured paired medians of −2.85% and +3.64% in the short
explanation, +1.58% and +5.69% in the medium opening turn, and −3.66% in the
long opening turn. The medium follow-ups measured −0.74% and −5.97%. The
long follow-up measured +1.27%. The short run ended at 358 occupied tokens,
the medium follow-up at 3,307 and the long follow-up at 12,386.

Reusing the CPU execution plan when llama.cpp reused the graph reduced
planning from 35–41 µs to about 0.1 µs on reused graphs. This amounts to
about 0.1% of the time for a generated token. The paired medians ranged
from +0.87% to +0.89% on the short Linux explanation and from −4.61% to
−1.68% on the short C11 answer. The medium pair measured +0.04% and −1.28%
over its two turns. The explanation transcripts matched the reference
byte for byte. The extended KV profiling run was stopped when the
session was shortened.

## Decision

No candidate established a net gain across short, medium and long natural
responses. The screening ran alongside desktop activity, and repeated
reference runs varied enough to obscure small differences in total decode
time. Keep the existing backend. The two build targets were rebuilt from
the original working tree. The terminal welcome screen measured 2,852 KiB
RSS with the model and inference module unmapped. Redirected input passed
generation, follow-up recall, status, reset and exit checks.

To reproduce the short reference measurement with four physical cores:

```sh
cmake --build build --target LFM3ngine-bench -j 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
taskset -c 0-3 ./build/LFM3ngine-bench --model "$model" --threads 4 \
  --context 32000 --max-tokens 241 --seed 412 \
  --prompt 'Explain how Linux reclaims memory under pressure. Use examples involving anonymous and file-backed pages. Give a detailed answer.'
```
