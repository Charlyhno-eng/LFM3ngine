# CPU decode with interleaved vocabulary rows and staggered weight reads

## Workloads

The baseline is `9edbc31`, native Release with GCC 13.3 on an i7-1195G7.
All runs used the warm LFM3-1.7B-Q4_K_M.gguf, four workers on CPUs 0–3,
a 32,000-token budget with Q8_0 cache, normal chat sampling, seed 412 and
a cap of 144 tokens per reply. Decode excludes the first token. The three
short prompts each started generation at position 107 including the template.

- Explain how Linux handles memory pressure on a small computer, with concrete examples.
- Write a C11 circular buffer for temperature readings and explain the edge cases.
- Write a short story about a lighthouse keeper who finds an abandoned violin.

For the longer conversation, the first turn started at position 6,921.
The follow-up started at 7,090. Reproduce the input from the baseline tree
with the commands below. Set `model` to the GGUF path.

```sh
{
    echo 'Based on these engineering notes, write a detailed deployment handbook for a small Linux device.'
    cat docs/linux.md docs/architecture.md docs/optimization/lfm3-four-thread-decode* \
        docs/optimization/lfm3-net-decode* | head -c 31000
    echo 'Now write the handbook.'
} > /tmp/lfm3-handbook.txt
taskset -c 0-3 build/LFM3ngine-bench --model "$model" -t 4 -c 32000 -s 412 -n 144 \
    -p "$(cat /tmp/lfm3-handbook.txt)" \
    -p 'Give a practical checklist for investigating slow replies on this device.'
```

## Within-reply comparisons

Each instrumented build rotated the baseline A and two candidates B and C
at every token in the order ABCCBA BCAACB CABBAC. The first projection
was part of prefill. Discarding the next five intervals left 23 balanced
groups of six intervals per reply. Each cell below is the median change
in decode throughput across the 23 groups, using the ratio of summed
intervals for A to those for the candidate in each group. Negative means
slower. Instrumentation used timestamps after sampling. Vocabulary trials
also timed the projection between worker barriers. Only standalone binaries
were used for startup and memory comparisons.

- **Four rows.** Interleave the same 2-bit weights from four vocabulary
  rows in each 64-byte load. Broadcast 16 activation bytes and use GFNI
  to extract each plane before VNNI accumulation. Apply the original scales
  and reduce each row in the original order. B used a single integer
  accumulator per block. C used four independent accumulators. The
  instrumented build held both layouts to switch without repacking.
- **Staggered Q4_K reads.** Start each worker's contiguous range at an
  offset of 16 (B) or 51 (C) rows times its worker index, then wrap to
  the skipped prefix. Keep small ranges unchanged when fewer than 65
  rows would remain. This tests whether staggering concurrent streams
  compensates for the extra stream starts.
- **Activation planes.** Keep the original weight layout. Transpose the
  16-byte chunks of each Q8_K activation block once per worker. Load
  all 64 packed bytes at once and extract four planes with GFNI instead
  of broadcasting four separate 16-byte loads. C also prefetches the next
  selected Q6_K row into L1 in 64-byte steps during rescoring.

| Variant | Linux | C11 | Fiction | Handbook | Follow-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four rows, one accumulator | −0.03% | −0.32% | −0.14% | −0.25% | −0.25% |
| Four rows, four accumulators | −0.23% | −0.34% | −0.42% | −0.14% | −0.21% |
| Offset 16 | −0.16% | −0.52% | −0.38% | −0.24% | −0.06% |
| Offset 51 | −0.45% | −0.61% | −0.53% | −0.66% | −0.52% |
| Activation planes | +0.16% | −0.10% | −0.09% | −0.05% | −0.01% |
| Activation planes with prefetch | +0.16% | −0.06% | +0.10% | +0.01% | −0.04% |

## Whole-process check for the four-row layout

Each workload ran in baseline, candidate, candidate, baseline order with
the single-accumulator candidate. Values below are two-run means, baseline
then candidate. Wall time and peak RSS cover both turns of the handbook.
The host session was interrupted between the first and second pairs of
long runs. Both pairs completed.

| Workload | Decode tok/s | First token (s) | Wall (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Linux | 27.94 → 29.75 | 0.455 → 0.440 | 5.775 → 5.425 | 1184.2 → 1183.9 |
| C11 | 29.40 → 30.17 | 0.480 → 0.515 | 5.550 → 5.440 | 1184.1 → 1184.1 |
| Fiction | 29.11 → 30.41 | 0.450 → 0.450 | 5.555 → 5.345 | 1184.2 → 1184.0 |
| Handbook | 31.22 → 34.42 | 28.745 → 28.600 | 38.515 → 37.400 | 1343.0 → 1343.3 |
| Follow-up | 31.27 → 34.35 | 0.300 → 0.290 | — | — |

The baseline alone moved from 27.99 to 34.45 tok/s on the handbook
and from 31.57 to 27.22 on C11. The apparent whole-process gains are
within this run-to-run variation. In the alternating test, the four-row
kernel lost projection throughput on all five turns. On Linux the
median projection took 2.189 ms for the original layout, 2.246 ms with
one accumulator and 2.286 ms with four.

## Decision

Keep the existing kernels. Neither offset improved any turn, and the
activation changes stayed between −0.10% and +0.16% with inconsistent
signs. All seven captured transcripts per workload were byte-identical,
including the three builds that rotated variants during generation.
The restored benchmark binary also matched the original byte for byte.
