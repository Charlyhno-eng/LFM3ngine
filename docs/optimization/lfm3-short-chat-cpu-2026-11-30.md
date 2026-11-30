# CPU throughput in short LFM3 conversations

The measurements use `LFM3-1.7B-Q4_K_M.gguf` and the sampler of the cat on a Core
i7-1195G7 under Linux 6.8.0-147. The portable is on the mains, with the
`balance_performance` profile. The binary llama.cpp b11960 are compiled with GCC 13.3 in
native release and run in series on four physical cores (`taskset -c 0-3`). The
reference is the binary of the working tree at the beginning of this trial, with already
integrated prefill and decoding optimizations. The first short-context measurements use
the default chat budget of 32,000 tokens and the Q8_0 cache. The throughput is about the
intervals between the first and last token generated.

## Changes

Both optimizations are active up to 1,024 tokens actually present in the sequence,
regardless of the context budget. After this threshold, the engine resumes the decoding
paths of the reference. This limit is set by the engine for each graph, including when a
response exceeds the threshold during generation.

- With four threads and four K/V heads in Q8_0, each thread takes a K/V head and its
  four query heads when the K/V tensor has a maximum of 1,024 positions. Below 512
  positions, it produces the normalized output directly for a causal or filling mask.
  From 512 positions it retains the existing calculation ranges and reduction order. The
  cutting by position remains used for the overall attention tensors beyond 1,024
  positions.
- When a SwiGLU activation of 7,680 elements is used only for the next FFN projection,
  each thread calculates its SwiGLU blocks and quantizes them in the shared Q8_K space.
  The Q4_K or Q6_K projection retains its scalar products and publication barrier.
  Fusion occurs when the projection receives a single activation vector.

The kernel comparisons cover 35 cases of attention between 256 and 1,280 positions and
10 FFN projections, with bit-to-bit tie. The variant that applied the direct path to
masks with finite bias produced a maximum deviation of `2.98 × 10⁻⁸` on one case. These
masks use the general path below 512 positions.

## Variations explored

Of the first three 128 tokens responses, Q4_K projections for a fixed width gave -2.33%
and -2.13% in the paired median. Q6_K specialization ranged from -1.89% to +1.98%. These
three variants were ruled out. Head distribution up to 1,024 positions and SwiGLU fusion
by block ranges were selected for the combined validation.

## First turns and follow-ups

Before adding the limit to 1,024 tokens, the first six turns each produce 192 tokens.
The order of passage alternates from one set to another. The median match gain is 0.22
tok/s (+0.77 %), with four out of six wins.

| Prompt | Reference, tok/s | New, tok/s | Variance |
| --- | ---: | ---: | ---: |
| Linux memory pages | 28.76 | 28.28 | −1.67 % |
| Lighthouse story | 28.13 | 28.41 | +1.00 % |
| SQLite Task Queue | 28.73 | 28.55 | −0.63 % |
| Thermal losses | 28.30 | 28.66 | +1.27 % |
| Ring buffer C11 | 29.30 | 29.66 | +1.23 % |
| Rainwater collection | 29.32 | 29.48 | +0.55 % |

Before adding the limit to 1,024 tokens, on both two-turn conversations, the first follow-up went from 29.26 to 29.52 tok/s (+0.89%) and the second from 29.37 to 29.29
tok/s (−0.27%). In the exploratory trials, the Linux follow-up varied from 27.33 to 29.69
tok/s using only the change to head scheduling. The smaller deviation observed at confirmation
illustrates the variability of the measurement. The responses of the confirmatory series
are identical in each pair. The peak RSS differs by less than 0.4 MiB.

Three first 128 token responses with the final binary confirm a median paired gain of
0.12 tok/s (+0.41%), with three out of three wins.

| Prompt | Reference, tok/s | Final binary, tok/s |
| --- | ---: | ---: |
| Lighthouse story | 29.62 | 29.74 |
| SQLite Task Queue | 29.58 | 29.83 |
| Linux memory pages | 29.14 | 29.18 |

The SQLite conversation with four turns and 224 tokens generated per turn gives 29.50 →
29.02, 29.84 → 29.84, 29.28 → 29.48 and 29.83 → 29.67 tok/s. The median matched
deviation is −0.27%. All responses of the final binary are identical to the reference in
both sets and the peak RSS varies by less than 0.3 MiB.

The F16 to 4,096 tokens cache reproduces the reference answers for each of the two and
four threads settings. With redirected input, the chat answers both turns then another question
after `/new`. At the start without question it occupies 2,088 KiB and the process opened
neither the GGUF nor the inference module.

## Long conversations

The first document brings 13,008 tokens, including dialogue format. The second scenario
adds a document of 12,511 tokens after the first answer and reaches about 25,600 tokens
of history. The respective budgets are 16,384 and 32,768 tokens. Two binary measurement
units load the same KV and recurrent states just before the last token of each document.
The following answers and re-launches are performed in normal decoding, without reset.
This method separates decode timing from document prefill.

In the 13,000-token scenario, the historical unbound variant slowed the decoding of the
first turn by 3.38% and 3.60% depending on the order of passage. The limit of 1,024
tokens removes the two new paths for calculating these conversations, including sliding window layers. After the last revision, the 698 instructions of the cluster kernel used
in long context correspond to the reference, the loading addresses near.

| History and turn | Reference, tok/s | Final binary, tok/s |
| --- | ---: | ---: |
| 13,000 tokens, first turn | 24.50 | 24.12 |
| 13,000 tokens, reminder | 24.72 | 24.84 |
| 13,000 tokens, last follow-up | 24.24 | 24.74 |
| 25,600 tokens, second document | 21.34 | 21.41 |
| 25,600 tokens, reminder | 21.00 | 21.41 |
| 25,600 tokens, last follow-up | 21.31 | 21.31 |

The responses are identical byte for byte and return to the `AUBE-47-MICA` code and
threshold of 68.4 °C in both scenarios. The first turn at 13,000 tokens remains 1.55
per cent lower in the final passage, a deviation from the order of the variation of the
reference between the passages. The peak RSS varies by less than 0.2 MiB on these two
pairs.

## Reproduction

The following command reproduces the SQLite conversation with two rounds. Compare
reference and current binaries with the same seed, then reverse their order to limit the
effect of temperature and CPU frequency. Session scripts and measurements are found in
`/tmp/mini-short-cpu.1`.

```sh
cmake --build build --target LFM3ngine LFM3ngine-bench -j 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
/usr/bin/time -f 'RSS %M KiB | wall %e s' taskset -c 0-3 ./build/LFM3ngine-bench \
  --model "$model" -t 4 -c 32000 -s 1630 -n 192 \
  -p 'Design a production-grade Python and SQLite job queue with two workers. Show the schema and code for claiming jobs, leases, and recovery, and explain contention in detail.' \
  -p 'Extend your design with leases, retries, and metrics. Show the SQL changes and a worker.'
```
