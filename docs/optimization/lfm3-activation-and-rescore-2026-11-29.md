# LFM3 activation preparation and rescoring

Trials start from `f1d9567`, with the preselection of the 2-bit vocabulary in 256-weight
blocks. They use the GGUF LFM3 1.7B Q4_K_M on the Intel Core i7-1195G7 in Linux, on the
sector. `LFM3ngine-bench` binaries are compiled in Release with GCC 13.3, native
instructions and llama.cpp b11960. All responses use four threads, the default sampler,
a context budget of 4,096 tokens and already cached GGUF pages. Trials of a series
follow and the order of binary alternates. The throughput excludes the first token. The text
is compared to byte for byte.

## Quantification of activations

Before the Q4_K and Q6_K projections, the engine represents the 256-value Q8_K block
activations. The AVX-512 prototype looks for the largest absolute value of the block,
takes up the sign of the first occurrence in case of tie and vectorizes the rounded and
then the sum of 16 values. It keeps separate operations for multiplication and rounding.
The test checked the values, scale factors and amounts of 117,000 blocks by comparison
with the scalar code, with null blocks, ex æquo and inputs close to the rounded
thresholds.

| Line width | Reference, μs | AVX-512, μs | Reduction of time |
| --- | ---: | ---: | ---: |
| 2,048 | 1,815 | 456 | −74.9 % |
| 7,680 | 7,891 | 2,029 | −74.3 % |

This microbenchmark measures a complete line on a single thread. In the engine, the
preparation is divided between the workers and its cost adds to the readings of the
weight matrices. The first three 128 token tests give +0.96% in the median. Confirmation
uses two seeds per set and 192 tokens per response.

The 12 confirmatory pairs give −1.33% in the median (−10.89 % to +1.43 %). The total
time increases by 0.71% in the median. The twelve texts are identical. The kernel is
excluded due to its measured effect on decoding. The gain of the microbenchmark relates
to a fraction of the work required for the generation of a token.

## Locality of vocabulary weights

Once the vocabulary is shortlisted, each worker recalculates up to 512 scores with Q6_K
weights. The prototype with bitmap reads the selected lines in the order of their
addresses. A second variant preloads the rows four positions in advance. The third one
retains the order of the bunch of candidates and only adds preloading.

| Variant | Median paired throughput, three responses of 128 tokens | Scope |
| --- | ---: | ---: |
| Bitmap | +0.00 % | −7.72 % to +2.22 % |
| Bitmap and preloading | −0.79 % | −0.90 % to +3.26 % |
| Ordering the pile and preloading | +2.95 % | −3.45 % to +3.23 % |

The Linux explanation instrumentation measures the recalculation of scores at 271 μs per
token for the reference main worker, compared with 254 μs with preloading in the order
of heap and 255 μs by adding the bitmap. The cost of shortlisting also varies between
these passages. The nine responses correspond to byte for byte.

Of three new pairs of 160 tokens, preloading in the order of heap gives +0.55% in the
median, with deviations of -1.36% to +0.65%. The total time decreases by 0.15% in the
median. All three variants are ruled out.

## Two projections and their activation in one operation

For dense layers, the gate and up projections read the same activation. The prototype
quantizes it once, processes the two projections by 64 line tiles and then applies
SwiGLU to the results. It uses the same scalar products and the same SwiGLU function as
the engine. The fusion applies to Q4_K projections of the expected form of LFM3 during
four thread decoding.

| Variant | Median paired throughput, three responses of 128 tokens | Scope |
| --- | ---: | ---: |
| Fusion, 64 tiles | +3.18 % | +0.30 % to +5.31 % |
| Fusion, tiles of 256 | −1.19 % | −3.61 % to +2.84 % |
| Fusion, 64 tiles, with Q8_K AVX-512 | +2.93 % | −0.92 % to +3.25 % |

The nine responses correspond to the byte. The three instructions are about eviction of
memory pages under Linux, a story about a lighthouse and a Python task queue with SQLite.

| 192 tokens response | Reference, tok/s | Fusion by 64, tok/s | Change |
| --- | ---: | ---: | ---: |
| Eviction of memory pages under Linux | 27.08 | 27.60 | +1.92 % |
| Watchmaker and Lighthouse Story | 28.52 | 27.41 | −3.89 % |
| Python and SQLite Task Queue | 27.96 | 27.98 | +0.07 % |
| Diagnosis of heat loss in a house | 28.54 | 27.95 | −2.07 % |
| Ring buffer in C11 | 28.23 | 27.59 | −2.27 % |
| Spanish story on water recovery | 28.02 | 27.84 | −0.64 % |

The median confirmation paired rate decreases by 1.35%. The total time increases by
0.91% in the median. The six responses remain the same and the resident memory peak
varies by less than 0.4 MiB.

An instrumented binary alternates the paths in blocks of 24 tokens within the same
response, with the first two tokens in each block excluded from the measurement. The
chronometer covers the calculation of the model. Of three 192 tokens responses, the
fusion by 64 gives -1.69% in the median and the division of the last eighth of the lines
between workers gives +0.85% (−2.75% to +1.35 %). The AVX-512 preparation of the Q8_K
blocks gives -0.10%.

## Selection of tokens by groups of eight

The sampler runs through the vocabulary scores to feed the pile of the best candidates.
The AVX2 version compares eight scores to the current threshold at a time. It then
examines the surviving candidates in the order of origin and checks again the heap
threshold before each insertion. The threshold can rise when a better score enters the
heap. The NaN trigger the same retreat to the complete sampler. The sorting, repeat
penalty, temperature and draw are common to both variants.

The first 160 tokens trials increased from 27.52 to 28.79 tok/s on Linux, from 27.58 to
28.53 on the narrative and from 27.86 to 28.44 on the code. The median paired gain is
3.44%. The three responses correspond to byte for byte. A correction test also
compares 256 pairs of identical piles after scanning, with equal scores, dense or sparse
vocabulary, and 32 folds due to NaNs.

On the same real scores, the instrumentation compares the two scans in alternating order
before proceeding with the draw. On 128 four thread steps, with the accelerated
vocabulary projection, the preparing the list takes 43.0 μs, down from 81.5 μs on
average. To three threads, with all available scores, it falls from 86.2 to 48.7 μs
on 128 stages. Both paths give the same candidates and the same ranking on 256 steps.
The isolated economy is about 38 μs on a token that takes about 36 ms in the trials to
four threads.

| Response of 160 tokens | Reference, tok/s | Integrated AVX2 scan, tok/s | Change |
| --- | ---: | ---: | ---: |
| Eviction of memory pages under Linux | 28.31 | 28.35 | +0.14 % |
| Watchmaker and Lighthouse Story | 28.70 | 27.36 | −4.67 % |
| Diagnosis of heat loss in a house | 28.01 | 28.47 | +1.64 % |
| Ring buffer in C11 | 27.89 | 28.72 | +2.98 % |

The median confirmatory paired throughput increased by 0.89%. The total time decreased by
0.90% in the median, the peak RSS varied by less than 0.3 MiB and the first token was
between -0.02 and +0.03 s of the reference. The four responses were consistent with the
nearest byte. Variations between pairs exceeded the isolated economy of scanning. The
end-to-end measurement gave an order of magnitude for these tests.

The AVX2 scan is integrated. It automatically activates when the architecture, compiler
and processor have the AVX2 path. Other buildings and processors use scalar scanning.
The `./build/LFM3ngine` test without arguments or variables `MINI_*` checks the
load on the first question, an answer that reuses the first turn then a response after
`/new`. Another pair with two 160 token turns on the circular buffers gives 27.78 →
27.17 tok/s in the first turn and 27.16 → 27.66 in the second. The combined throughput
varies by -0.20%. Both turns are identical to byte for byte.

The raw measurements and prototypes are in `/tmp/mini-lfm3-locality/` and
`/tmp/mini-lfm3-more/`.
