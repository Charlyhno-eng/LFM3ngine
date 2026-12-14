# Balancing Q3 decoding across CPU cores

Start from the [scale search and prefetch build](lfm3-q3-scale-search-2026-12-13.md).
Use the [same model, prompts, seed and CPU affinity](lfm3-packed-weights-2026-12-13.md#conditions)
on the i7-1195G7. Run one fresh LFM3ngine-bench process at a time with
the warm LFM3 1.7B Q4_K_M GGUF, 32,768 positions of capacity and four
threads. Exclude an initial screen in which benchmarks overlapped.
Pool decode intervals using the printed rates. Report mean first-token
and wall times in seconds and peak RSS in KiB.

## Short screens

The original Q3 kernel assigns each worker a contiguous quarter of the
matrix. The candidate assigns each worker half its usual rows, rounded
down to a multiple of 16. Workers then claim blocks of 64 remaining
rows using the existing ggml chunk counter. The quantization barrier
publishes the initial counter value of four. Each claim returns a unique
index. Checking all 120 eligible heights (64 through 7,680 in steps of
64) gave complete, nonoverlapping coverage with whole 16-row tiles.
The weight layout, activation quantization and accumulation order within
each output stay the same.

For French (111 positions, 112 tokens), run static, 7/8 fixed with
16-row claims, 3/4 with 32, 1/2 with 64, rotated, then reverse.
Rotation offsets the first tile group by three groups per worker
and wraps around within each worker's original slice. For C (107
positions, 144 tokens), run static, 1/2 with 64, pooled, then reverse.
Pooled packs Q3 matrices into 64 MiB allocations with huge-page advice.
Each variant contributes two replies per tested prompt.

| Prompt | Variant | tok/s | First token | Wall | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| French | Static | 40.40 | 1.975 | 4.915 | 1744776 |
| French | 7/8 and 16 | 38.27 | 1.995 | 5.090 | 1744968 |
| French | 3/4 and 32 | 38.69 | 1.975 | 5.045 | 1744896 |
| French | 1/2 and 64 | 41.84 | 1.945 | 4.795 | 1744888 |
| French | Rotated | 39.99 | 1.925 | 4.885 | 1744740 |
| C | Static | 41.57 | 1.955 | 5.585 | 1742788 |
| C | 1/2 and 64 | 42.70 | 2.065 | 5.605 | 1742552 |
| C | Pooled | 40.75 | 2.045 | 5.740 | 1751376 |

All four-worker texts matched per prompt. A separate French run on
CPUs 0–7 with eight workers, Q3 and split vocabulary enabled returned
29.02 tok/s and different text. That build also changes the vocabulary
partition and uses the default KV format because Q8 requires four
workers. This is a configuration comparison, not an isolated SMT test.
Discard eight workers, rotation, smaller claims and pooled allocations.

## Validation

Across the two pinned short screens the 64-row schedule rose from
41.05 to 42.32 tok/s (+3.09%, 508 intervals per build). Selection
on these prompts can overestimate the gain.

Use the GPL prompt (5,040 initial positions) and append a second
`-p "Give a concrete example for a company shipping a modified binary, in plain language."`
in the same process, with a 144-token cap per turn. Run static, candidate,
candidate, static. Then remove CPU affinity and ask “Écris une courte
nouvelle où un facteur découvre une lettre qui lui est destinée.” with
a 240-token cap in candidate, static, static, candidate order.

| Workload | Schedule | tok/s | First token per turn | Wall per process | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| GPL and follow-up | Static | 38.45 | 21.985 / 0.315 | 29.935 | 1883320 |
| GPL and follow-up | 64 rows | 38.15 | 21.980 / 0.280 | 29.955 | 1883320 |
| Story | Static | 41.45 | 2.045 | 8.005 | 1744588 |
| Story | 64 rows | 41.97 | 1.990 | 7.880 | 1744448 |

The GPL pair lost 0.79% across 572 intervals per build. The story
gained 1.26% across 478 intervals per build. The text of both GPL
turns and the story matched across builds after removing timing lines.
The small differences are within observed run variability.

Restricting 64-row claims to matrices with 7,680 outputs gave
42.55 → 42.40 tok/s on French with a 192-token cap in static,
candidate, candidate, static order. Mean first-token time was
2.01 → 2.10 s, wall 6.69 → 6.80 s and peak RSS 1745852 → 1745808 KiB.
Text matched. Retain the original static Q3 schedule because the
short-screen gains did not hold across context lengths.
