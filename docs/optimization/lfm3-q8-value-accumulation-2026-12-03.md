# Register accumulation for Q8_0 decode attention

The reference is the local tree at `f88971b` with the December 2 paired
softmax already applied. At a fixed softmax maximum, the reference computes
weights for two positions together, then accumulates the two value rows
separately. The pair variant holds each accumulation vector across both
rows. This saves an intermediate load and store while preserving the order
of the floating-point operations. The second prototype buffers up to four
eligible pairs and applies them to each value block together.

## Conditions

The only model was LFM3 1.7B Q4_K_M. The benchmark used a warm GGUF, GCC 13.3
native Release, llama.cpp b11960, four threads pinned to separate physical
cores on an Intel Core i7-1195G7, and a 32,000-token Q8_0 context budget.
One inference process ran at a time under the default chat sampler.
Decode speed measures the intervals after the first token. Each comparison
ran the reference and candidate adjacently, in opposite orders for the
audit and review. Peak RSS and wall time came from GNU time.

The audit used about 35,000 characters of optimization reports and asked for
an audit plan, then for an inventory code and numeric threshold entered
before those reports. The French review used about 26,000 characters of
different reports and asked for a review followed by an embedded Linux
validation plan. The short control asked for a SQLite queue design and a
follow-up on fault testing. The three cases used seeds 2026, 711 and 52,
respectively, and a cap of 192 generated tokens per turn.

## Results

| Workload | Pair, reference → candidate (tok/s) | Up to four pairs, reference → candidate (tok/s) |
| --- | ---: | ---: |
| Audit plan | 24.34 → 24.81 | 24.56 → 25.29 |
| Inventory follow-up | 23.65 → 24.68 | 24.30 → 25.38 |
| French review | 25.07 → 25.90 | 25.62 → 25.86 |
| Validation follow-up | 25.55 → 26.10 | 25.06 → 25.77 |
| Short SQLite design | 26.94 → 27.08 | 28.36 → 27.69 |
| Short fault-testing follow-up | 26.36 → 27.03 | 27.85 → 27.51 |
| Median paired change, two long histories | +2.73% | +2.90% |

Both variants produced byte-identical replies in all six paired turns.
The audit follow-up returned the original inventory code and temperature.
A direct comparison of partial maxima, sums and accumulated values was
bit-identical in 3,168 cases spanning cache lengths, head counts, masks,
slice starts, logit scales and all four rounding modes.

Peak RSS differences ranged from −68 to +188 KiB for the pair and −416 to
+120 KiB for up to four pairs. Across the two long histories, total wall time
changed by +0.96 s and −0.53 s for the pair and −0.45 s and −0.37 s
for up to four pairs. The first audit prompt took longer to prefill in
the pair run, so the decode speedup did not reduce that run's total time.
The short control remains outside the paired softmax path. Its rates show
the variation across these runs.

The larger batch was discarded. Its median advantage over a single pair on
long histories was 0.17 percentage points in separate comparisons, and
both short controls were slower. The pair keeps the existing Q8_0 cache
layout and avoids buffering rows between iterations.

## Final decision

The final comparison used a separate four-turn conversation with 26,334
question tokens in total, before chat framing and prior replies. The
questions introduced three sets of engineering reports, then asked for
the code and threshold placed at the start of the first message. The seed
was 815 and every turn generated 168 tokens. The pair ran first.

| Turn | Reference → pair (tok/s) | Paired change |
| --- | ---: | ---: |
| Audit outline | 25.98 → 25.76 | −0.85% |
| Compare the reports | 22.59 → 23.62 | +4.56% |
| Draft a validation plan | 21.04 → 21.44 | +1.90% |
| Recall the inventory entry | 21.06 → 21.64 | +2.75% |

All four replies matched byte for byte and the last reply returned
`AUBE-47-MICA` and 68.4 °C. Peak RSS increased by 156 KiB. Total wall time
went from 202.52 s to 199.93 s. Across the eight long-history turns the
pair won seven comparisons and the median paired change was **+2.45%**.
The pair was kept.

The terminal smoke test used redirected input and the rebuilt engine
module. It reported 2.2 MiB RSS before loading the model, then reused the
Q8_0 context and recalled a label on a follow-up. The benchmark runner,
kernel comparison and raw timings are in `/tmp/lfm3-values.kpe6fJ`.
