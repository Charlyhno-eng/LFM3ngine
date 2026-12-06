# Fast CPU output projection for LFM3

This report describes the first version, with a scale factor for 64 weight. The current
engine groups the weights in blocks of 256. [256-weight blocks](lfm3-output-blocks-2026-11-29.md)

The newer kernel is also enabled with one to three threads on supported builds.
[Low-thread benchmark](lfm3-vocabulary-threads-2026-12-05.md)

LFM3 scores 128,000 tokens at each generation step. The Q6_K matrix that assigns these
scores weighs 215,040,000 bytes in the GGUF tested. The engine constructs a 2-bit
representation of this matrix in memory. It presets 512 tokens per thread, then
recalculates their score with the original Q6_K matrix. It also recalculates the
end-of-generation tokens score. Model weights and input embeddings come from the
original GGUF.

LFM3ngine automatically activates this acceleration at the usual launch. It
requires four threads, a compatible GGUF and a build GCC x86-64 with AVX-512BW,
AVX-512VL and VNNI. The engine allocates approximately 70 MiB to the first use and
reuses the weights at 2 bits on the next turns. It calculates the score for all
vocabulary when the acceleration is unavailable. Approximate sorting can rule out a
viable candidate and modify the generated text.

## Benchmark setup

CPU Intel Core i7-1195G7, Linux, GCC 13.3 Release native, llama.cpp b11960, four threads
and pages of the already cached model. All measurements use `LFM3ngine-bench` and
the same `LFM3-1.7B-Q4_K_M.gguf` of 1,099,627,808 bytes. Each trial starts a new process
with a context of 4,096 tokens and a attention cache F16. The order of passage of both
configurations alternates. The throughput excludes the first token. RAM is the peak RSS of the
process. The total time covers loading, generation and output.

The throughput instructions are a watchmaker on an island during a storm, a French explanation
of the eviction of memory pages under Linux and a Python task queue with SQLite. Two
other instructions, on thermal transfer in French and water recovery in a coastal city
in Spanish, are used to check the greyy mode.

## Final binary results

The responses of 192 tokens use the sampling of the cat with seed 2026. The longer
narrative stops on its own after 304 tokens. For this campaign, the same binary allowed
to compare the complete calculation and sorting with the same set.

| Answer | Complete calculation, tok/s | Accelerated sorting, tok/s | Throughput gain | Total time |
| --- | ---: | ---: | ---: | ---: |
| Récit, 192 tokens | 24.57 | 27.27 | +10.99 % | 8.53 → 7.92 s |
| Linux memory cache, 192 tokens | 24.91 | 28.14 | +12.97 % | 8.56 → 7.84 s |
| Python and SQLite Code, 192 tokens | 25.31 | 27.44 | +8.42 % | 8.40 → 8.00 s |
| Complete story, 304 tokens | 25.75 | 28.02 | +8.82 % | 12.59 → 11.79 s |

Of the three pairs of 192 tokens, the median paired gain is 10.99% in throughput and 7.15% in
total time. The first token arrives 0.15 to 0.18 s later. The peak RSS increases by
about 70 MiB. The four pairs reproduce the same text to byte for byte. The two
additional greyy responses of 96 tokens are also identical. On the thermal transfer, the
throughput increases from 24.42 to 28.37 tok/s. On the Spanish narrative, it increases from
25.64 to 27.48 tok/s.

A first scalar version had given +8.92% in median over six pairs of 192 tokens with two
seeds, with the same text in each pair. Vectorized preparation of the final version
reduced the time token from 0.57 to 0.58 s compared to this version in the three
comparisons on 128 tokens.

The cat's re-directed input test checked the delayed loading, two turns, and then a new
response after reset and reloading of the GGUF. At startup, the process occupied 2,084
KiB of RSS. The engine and model were loaded at the first question.

## Default activation check

Three pairs of 192 tokens, on the same CPU and GGUF, compare the old complete
calculation to the current binary by launching the benchmark without `MINI_*`
environment variable.

| Answer | Complete calculation, tok/s | Current biary, tok/s | Gain |
| --- | ---: | ---: | ---: |
| Linux memory cache | 24.79 | 28.07 | +13.2 % |
| Story | 25.57 | 28.00 | +9.5 % |
| Python and SQLite Code | 25.75 | 27.79 | +7.9 % |

The text matches byte for byte in all three pairs. The peak RSS increases from 70
to 71 MiB and the first token arrives 0.11 to 0.18 s later. Automatic activation is
kept.

The direct launch of the chat without setting has also been checked. The engine and GGUF
remain missing from the memory on startup (2,084 KiB of RSS). The three responses of the
test, one after reloading, reach 28.76 to 28.81 tok/s.

## Other tests

| Variant | Throughput over natural responses | Decision |
| --- | --- | --- |
| FFN and SwiGLU Projections merged, 64 tiles | +0.71 % to +4.02 % on three short tests | Separate prototype |
| 4 bit projection, with recalculation of lines near the threshold | −5.03 % to −10.80 % | Dropped |
| Projection to 1 bit, 8,192 candidates | +0.07% on the narrative and -5.14% on Linux, compared to the 2-bit prototype | Dropped |
| 2 bit sorting, total 1,024 candidates | +9.25% to +13.57% on three short runs, eight missing scores in the top 50 Linux test | Expanded to 2,048 candidates |

In the 4-bit variant, a terminal based on the residue standard recalculates between 22%
and 65% of the vocabulary with the original weights. The cost of these readings is added
to that of the approach projection. In 1 bit, the sorting removes one candidate from the
top 50 on each of the two instructions audited.

The 2-bit screening of 2,048 candidates retains the first candidate and top 50 out of
the 480 audited steps at 96 tokens for each of the three additional speed speeds and two
additional prompts. It removes 20 candidates from all 54,720 scores in the top 114. This
audit maintains the complete calculation to separate the sorting coverage from its
possible effects on the rest of the answer.

## Reproduction

To reproduce the comparison, use a reference binary that calculates the score of all
vocabulary and current binary.

```sh
cmake --build build --target LFM3ngine-bench --parallel 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
question='Explains in depth how Linux decides which memory pages to dump under pressure. Develops with a concrete example that contrasts anonymous pages with those associated with files.'
reference=/path/to/reference/LFM3ngine-bench
/usr/bin/time -f '%M KiB %e s' "$reference" \
    --model "$model" --threads 4 --context 4096 --seed 2026 --max-tokens 192 --prompt "$question"
/usr/bin/time -f '%M KiB %e s' ./build/LFM3ngine-bench \
    --model "$model" --threads 4 --context 4096 --seed 2026 --max-tokens 192 --prompt "$question"
```

Raw measurements, comparison binaries and campaign scripts are in `/tmp/mini-lfm3-max/`.
