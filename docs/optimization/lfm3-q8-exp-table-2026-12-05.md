# Lookup-table exponential in Q8_0 decode attention

The experimental eight-lane softmax for two consecutive cache positions uses one AVX-512
register for eight fractional powers of two. Range reduction to
`[-log(2)/16, log(2)/16]` allows a fifth-degree polynomial in place of the
seventh-degree polynomial. A vector lookup and an integer exponent adjustment
restore the scale. The glibc `expf` fallback still handles inputs near a
binary32 rounding midpoint.

The dispatch uses this path on supported builds with at least 4,096 cached
positions and round-to-nearest mode. Both positions must qualify for the
existing paired softmax. The reductions, mask handling and value accumulation
use the existing order.

## Numerical verification

The new eight-lane exponential matched the local glibc 2.39 `expf` for all
1,117,782,017 binary32 inputs from −80 through negative zero, inclusive.

## Benchmark

The reference was the working tree immediately before the exponential change.
All runs used a warm LFM3 1.7B Q4_K_M GGUF, GCC 13.3 native Release, four workers
on physical cores 0–3 of the Core i7-1195G7, and the default sampler with
seed 412. The Q8_0 runs used a context budget of 32,000 tokens. Decode rates
measure the intervals after the first token.

The alternating binary switched kernels every eight token intervals. Each
cycle comprised 16 intervals per kernel in reference, candidate, candidate,
reference order or in the reverse order. The two histories used 23,174 and
55,000 characters of project reports, with a follow-up that retrieved a fact
from the beginning. Replies were capped at 241 tokens.

The temporary sources, binaries and raw logs are in `/tmp/lfm3-gain.CuepAW`.

## Results and decision

| Experiment and history | First turn | Follow-up |
| --- | ---: | ---: |
| Lookup table, 23,174 characters | +1.06% | +3.16% |
| Lookup table, same history with reversed order | −2.36% | −0.07% |
| Lookup table, 55,000 characters, reversed order | −0.32% | +0.12% |
| Register accumulators for 32 positions, 23,174 characters | +0.43% | −1.54% |
| Register accumulators for 32 positions, 55,000 characters | +0.83% | −0.81% |
| Register accumulators with a fixed maximum fast path, 23,174 characters | +0.17% | −0.05% |
| 16-lane single-precision exponential, 23,174 characters | −1.96% | +0.89% |

The table alone gave 28.48 and 28.30 tok/s in the two complete candidate runs
on the first turn and 28.53 and 28.57 on the follow-up. The bracketing reference
runs measured 28.48 and 28.52 on the first turn and 28.51 and 27.64 on the
follow-up. The reference and candidate returned identical text on the short
controls and the 23,174-character history.

The register-accumulation variant with binary64 exponentials reproduced the
attention partials in 400 cases with varied masks, logit scales and slice
boundaries. On three short prompts, the paired experiment measured +1.23%,
+0.96% and +1.44%. In separate processes, the explanation of Linux memory
reclaim improved by 2.26%, the C11 ring buffer lost 0.34% and the story lost
0.36%. The direction of the gain varied between the measurement methods.

The Q8_0 prototypes were discarded. The larger gain in the original lookup
table run did not reproduce on the same conversation with reversed order.
