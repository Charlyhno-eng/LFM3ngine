# 256-weight blocks for LFM3 output projection

The 2-bit projection of the vocabulary now shares a scale factor between 256 weights.
The block corresponds to a Q8_K activation block. The kernel sums the four SIMD integer lanes before applying the scale factor. Each thread prepares once by token the
correction that converts unsigned codes into signed levels. The GFNI instruction decodes
the weight bits when it is available for compilation. The AVX-512 variant uses offsets
and masks.

The vocabulary projection shrinks from 70.31 to 64.45 MiB. For each generated
token, the engine recalculates the scores of 2,048 candidates and end-of-generation
tokens with GGUF Q6_K weights. New scale factors can change the preselection.
Acceleration is automatic with the [basic command](../linux.md#automatic-generation-acceleration).

## Benchmark setup

The trials use `LFM3-1.7B-Q4_K_M.gguf` exclusively on an Intel Core i7-1195G7 on Linux,
on mains power. Both binaries use llama.cpp b11960, GCC 13.3 in Release with native
instructions, four threads and GGUF pages already cached. The reference is the `2246aa0`
version with 2-bit projection in 64-weight blocks, already enabled by default.

The six pairs generate up to 192 tokens with the default sampler, seed 2026 and a
context of 4,096 tokens in F16. Processes are run in series and order alternates between
instructions. Throughput measurements exclude the first token. GNU `time` measures total time
and peak RSS. Text comparisons use the SHA-256 of the standard output.

## Generation throughput

| Answer | Blocks of 64, tok/s | Blocks of 256 tok/s | Gain |
| --- | ---: | ---: | ---: |
| Eviction of memory pages under Linux | 25.01 | 25.82 | +3.24 % |
| Watchmaker and Lighthouse Story | 25.49 | 26.42 | +3.65 % |
| Python and SQLite Task Queue | 25.58 | 27.09 | +5.90 % |
| Diagnosis of heat loss in a house | 26.40 | 27.35 | +3.60 % |
| Ring buffer in C11 | 25.27 | 25.90 | +2.49 % |
| Spanish story on water recovery | 25.95 | 26.66 | +2.74 % |

The median paired gain is 3.42% in throughput and the total time decreases by 3.01%. The
first token reaches between 0.00 and 0.04 s earlier. The peak RSS decreases from 5.6 to
6.1 MiB. The six pairs give the same text to byte for byte. Blocks of 256 are
retained.

On the story extended to 320 tokens, the benchmark compiled in the repository
increased from 25.32 to 26.51 tok/s (+4.70%) with the same text. The total time went
from 13.65 to 13.07 s and the peak RSS dropped by 6.1 MiB.

## Verification of candidates

An instrumented benchmark recalculated the 128,000 Q6_K scores at each step of the six
sets, limited to 64 tokens. He compared the best scores with those covered by the
shortlisting, before the repeat penalty. The three variants generated the same text.

| Block size | Best tokens out of 384 steps | Top 50 out of 19,200 | Top 114 out of 43,776 |
| --- | ---: | ---: | ---: |
| 64 | 0 | 0 | 30 |
| 128 | 0 | 1 | 34 |
| 256 | 0 | 1 | 46 |

The two SIMD paths, with and without GFNI, reproduced the scores of a scalar calculation
of the 2-bit projection on 16,384 test lines. The binary compiled in the repository
reproduced the output of the four threads prototype with the default sampler and in
greedy. At three threads, it reproduced the output of the reference version.

The launch without arguments deferred loading the inference engine and GGUF until the first
question. The process occupied 2,052 KiB of RSS at the reception. The test generated two
answers in the same conversation then a new response after reset and reloading.

## Other tests

| Variant | Median throughput difference in the first test, on three instructions | Decision |
| --- | ---: | --- |
| Transposed projection, 16 SIMD rows | +0.55 % | Dropped |
| Projection transposed, four SIMD lines | +0.63 % | Dropped |
| Fusion of the two FFN and SwiGLU projections | −0.11 % | Dropped |
| Recalculation Q6_K in the order of file with preread | −3.59 % | Dropped |
| Preselection in two passes, half of the dimensions then full projection on 8,192 candidates | −0.83 % | Dropped |
| Projection on 1,536 dimensions and recalculation of 2,048 candidates | +1.16 % | Dropped due to inconsistent throughput |
| 2 MiB memory pages for projection | −1.24 % | Dropped |
| Sampler SIMD Filter | −3.33 % | Dropped |

Compared with 64-weight blocks, the prototypes using 128 and 256 weights gave +4.14% and +6.95% in the median on six pairs
of 192 tokens with two seeds, respectively. Measurements varied with machine load. On
the profile of the Linux explanation, the main thread devoted 3.68 ms per step to
calculating the approximate scores and selecting candidates with blocks of 64, 2.91 ms
with 128 and 2.62 ms with 256. The final binary also prepares the correction at the
block of 256.

A prototype of the Q8_0 attention cache grouped 32 positions to keep the values
accumulated in SIMD registers. Two 128 token pairs, in a context of 8,192, asked to
build a protocol from the architecture and usage guides on Linux. Both variants used the
reference projection in blocks of 64. The throughput evolved from 25.05 to 25.19 and then
from 25.44 to 25.55 tok/s. Texts corresponded exactly. This gain from 0.43 to 0.56% on
one set remained at the prototype stage.

## Reproduction

The command uses an English translation of the original French prompt.
Save the reference benchmark, then compile the current version. Alternate both binaries
with the same set and compare their output.

```sh
cmake --build build --target LFM3ngine-bench --parallel 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
prompt='Explain in detail how Linux decides which memory pages to evict under pressure. Give a concrete example that contrasts anonymous and file-backed pages.'
reference=/path/to/reference/LFM3ngine-bench
/usr/bin/time -f '%M KiB %e s' "$reference" --model "$model" \
  --threads 4 --context 4096 --seed 2026 --max-tokens 192 --prompt "$prompt" > /tmp/lfm3-before.txt
/usr/bin/time -f '%M KiB %e s' ./build/LFM3ngine-bench --model "$model" \
  --threads 4 --context 4096 --seed 2026 --max-tokens 192 --prompt "$prompt" > /tmp/lfm3-after.txt
cmp /tmp/lfm3-before.txt /tmp/lfm3-after.txt
```

The raw scripts and measurements of this campaign are in `/tmp/mini-lfm3-next/`.
