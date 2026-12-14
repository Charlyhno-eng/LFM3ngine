# Q3 scale selection and prefetch

Start with the uncommitted [integrated VNNI kernel](lfm3-q3-vnni-2026-12-13.md#application-integration)
on top of 5ca073e. The 20% target applies to decode after the first
token in each context range. Measure cache preparation separately through
time to first token (TTFT).

## Scale selection

For each group of 32 weights, store all 18 weighted squared errors on
the stack. Reduce the first 16 in one vector and find the first matching
lane. Check the last two with strict comparisons. This preserves the
previous tie order, including repeated magnitudes at the ends of the
scale range. Recompute the winning codes using the signed scale. This
removes the conditional updates of two vectors inside the search.
It changes work on the first visit to each cached matrix. There is no
change to the number of bits, the calibration sample, the stored layout
or the number of bytes read per subsequent token.

A standalone GCC native comparison of the two packing functions checked
20,000 blocks of 256 weights. Cycle through all 16 output lanes, powers
of two from 2^-20 to 2^-3 times random integers in [-512,512], random
importance and signed means. Include all-zero weights every 11th block,
zero importance every 23rd and zero means every seventh. All tile bytes
and returned float corrections matched. This checks equivalence to the
existing lossy cache, not accuracy against the original GGUF.

## Decode experiments

In an initial French screen, prefetching three planes with the NTA hint
at distances of 4, 8, 16 and 32 tiles gave 34.21, 31.33, 28.35 and
25.71 tok/s respectively after a 40.17 baseline. Discard NTA. The T0
hint at four tiles gave 42.03 and 42.18, but the surrounding baseline
varied from 33.77 to 41.08. Some builds ran during screening. Use
separate runs below for decisions. The bounded T0 version switches the
lookahead to zero for the final 16 rows of each worker.

## Comparison

Use the [same three prompts](lfm3-packed-weights-2026-12-13.md#conditions)
on the i7-1195G7, native GCC Release, warm LFM3 1.7B Q4_K_M,
LFM3ngine-bench pinned to CPUs 0–3 with four workers, context capacity
32,768, seed 412, default sampler and 144 tokens per reply. Each process
starts a fresh conversation. Pool equal-length replies by harmonic mean
of printed decode rates. Report mean TTFT and wall time in seconds and
maximum process RSS in KiB from GNU time.

Use B for baseline, S for scale selection alone and P for scale
selection plus bounded T0 prefetch. Run B P S S P B for French
(111 positions) and B S P P S B for C (107 positions). Each row
compares two baseline replies with two candidate replies. The two
variants share the same baseline on short prompts.

| Prompt | Variant | Decode tok/s | Change | TTFT | Wall | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| French | S | 40.12 → 41.14 | +2.55% | 2.325 / 2.055 | 6.080 / 5.730 | 1745144 / 1745512 |
| C | S | 40.51 → 39.23 | −3.17% | 2.380 / 2.035 | 6.100 / 5.880 | 1742816 / 1742968 |
| French | P | 40.12 → 40.73 | +1.53% | 2.325 / 1.965 | 6.080 / 5.675 | 1745144 / 1745048 |
| C | P | 40.51 → 41.28 | +1.90% | 2.380 / 2.050 | 6.100 / 5.710 | 1742816 / 1742828 |

The four short replies per build give 40.31 / 40.16 / 41.00 tok/s
for B / S / P. Mean process duration is 6.090 / 5.805 / 5.693 s.
The more consistent improvement is the time to first token, especially
since S does not modify the decode loop. Individual baseline rates
on the C prompt (41.83 and 39.27) span more than the observed gain
for P.

For the GPL prompt (5,040 positions) run B S S B then P B B P.
Use each series' own baseline.

| Prompt | Variant | Decode tok/s | Change | TTFT | Wall | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GPL | S | 38.09 → 35.65 | −6.40% | 22.255 / 21.920 | 26.210 / 26.130 | 1883340 / 1883232 |
| GPL | P | 37.95 → 38.72 | +2.03% | 22.265 / 21.975 | 26.225 / 25.870 | 1883264 / 1883244 |

S gave 34.20 and 37.23 tok/s between baselines of 38.20 and 37.98.
P gave 38.44 and 39.00 around baselines of 37.80 and 38.10. All
timed text matched byte for byte within each prompt after excluding
timing lines. The 144-token cap limits what can be inferred about
answer quality. For example, both C replies stop inside the function.

## Decision

Keep P on the existing four-worker GFNI/VNNI path. Both short prompts
and the longer history show lower TTFT and wall time, with modest
positive decode results. Two measurements per prompt and variant
cannot establish a reliable 2% speedup. The 20% target would require
48.37 tok/s on short prompts and 45.54 on GPL. There is no evidence
here for a gain of that size. The same 514.72 MiB of Q3 tiles alone
would require about 26.1 GB/s of logical reads at 48.37 tok/s,
before the original GGUF projections, vocabulary and attention.

The standalone comparison also passed with AddressSanitizer and
UndefinedBehaviorSanitizer, including 240 bitwise matvec comparisons
using synthetic inputs of width 2,048 and 7,680 and worker slices
from 16 to 1,920 rows in steps of 16. The shortest slice exercises
the final-row guard. The rebuilt chat answered a redirected French
question using the same GGUF.
