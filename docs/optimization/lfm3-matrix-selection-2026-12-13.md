# Extending the calibrated cache to more projections

Use the [corrected three-bit cache](lfm3-correction-2026-12-12.md) at
5ca073e as baseline. Keep 32 weights per scale, input energy weighting,
the damped row correction, original prompt processing and original K/V
weights. Compare additional matrices without changing the model file,
sampler or vocabulary shortlist.

- **First** compresses the three feed-forward projections and convolution
  input of block zero. The four matrices add 59,768,832 weights and
  23.16 MiB of tiles. All convolution outputs retain GGUF precision.
- **Conv** compresses the 12 remaining convolution outputs outside
  block zero. This adds 19.5 MiB of tiles.
- **Both** combines those two changes. **Both ×1.03** also changes the
  global correction for shrinkage from 1.02 to 1.03.
- **All except K/V** also compresses the first convolution output with
  the original 1.02 multiplier. **Balanced** starts from this set and
  scales each column of the 2,048-input matrices by the fourth root of
  its relative calibration energy. Divide the input and correction mean
  by that factor and the fitting importance by its square. Leave the
  7,680-input projections unchanged so fused SwiGLU uses the same units
  as ordinary decode.

## Quality

Use the [fixed continuations](lfm3-calibrated-decode-2026-12-12.md#next-token-checks)
with full vocabulary logits. The first 512 tokens cover Linux usage and
the C sampler. The second 512 cover architecture and the GPL. Each cell
reports top-1 hits and perplexity. The baseline for 1,024 tokens comes
from the previous correction report. The first two baseline files were
rescored here and matched the previous report.

| Cache | First 512 | All 1,024 |
| --- | ---: | ---: |
| Baseline | 249 / 14.82 | 503 / 14.84 |
| First | 251 / 15.01 | 500 / 14.98 |
| Conv | 245 / 15.20 | — |
| All except K/V | 242 / 15.51 | — |
| Balanced | 243 / 17.23 | 488 / 16.50 |
| Both ×1.03 | 245 / 15.33 | 500 / 15.20 |

First and Both ×1.03 lost three hits each out of 1,024. The probability
assigned to the recorded tokens fell more for Both ×1.03. In the French
reply, First invented “surfaces asphodilées” and dropped a word in
“Manque d végétation”. Both ×1.03 gave a readable explanation. All
three builds interpreted sorted lists as arrays in C. The short answer
cap does not let us judge the correctness of a finished function.

## Decode

Use the [same prompts and machine](lfm3-packed-weights-2026-12-13.md#conditions)
as the layout comparison. These tests ran later under different host
load. Use only baselines from the same series. For separate processes,
run baseline, Both ×1.03, First on the French and GPL prompts and reverse
the order on C. Record 144 tokens per reply. Another inference process
used CPU during the C runs. Exclude these from speed comparisons.

For the within-reply check, a temporary instrumented build prepares the
union of the caches at prefill. Switch modes before each decode in the
order baseline, First, Both ×1.03, Both ×1.03, First, baseline.
Measure sample-to-sample time including token output and sampling.
Keep complete six-interval groups, with a 289-token cap. This shares
one generated history across the three configurations. It estimates
decode cost under changing host load. It cannot measure quality, startup
or memory use of a standalone configuration.

| Separate run | tok/s | First token (s) | Wall (s) | Peak RSS (KiB) |
| --- | ---: | ---: | ---: | ---: |
| French baseline | 38.19 | 2.49 | 6.45 | 1,744,192 |
| French First | 39.31 | 2.64 | 6.50 | 1,766,340 |
| French Both ×1.03 | 37.19 | 2.64 | 6.71 | 1,786,348 |
| GPL baseline | 36.32 | 23.16 | 27.32 | 1,882,164 |
| GPL First | 36.77 | 27.61 | 31.71 | 1,906,188 |
| GPL Both ×1.03 | 37.00 | 22.74 | 26.84 | 1,926,196 |

Treat long prefill times with caution. Compilation overlapped part of
baseline prefill and another inference process ran during First prefill.

| Within reply | Baseline tok/s | First tok/s | Both ×1.03 tok/s |
| --- | ---: | ---: | ---: |
| French | 38.91 | 38.77 | 37.96 |
| C | 40.23 | 40.72 | 40.48 |
| GPL | 40.56 | 41.37 | 42.86 |
| Pooled | 39.87 | 40.23 | 40.28 |

Each mode contributed 96 French, 96 C and 90 GPL intervals. Divide
282 by the sum of those interval durations. The pooled changes were
+0.90% and +1.03%. Both ×1.03 ranged from −2.45% on French to +5.66%
on GPL. Median relative speed changes within the 141 six-interval
groups were +1.21% and +1.87%.

## Decision

Keep 5ca073e. Extending coverage has little leverage left. The two
sets together contain 90 × 2²⁰ Q4_K and 15 × 2²⁰ Q6_K weights. At
144 and 210 bytes per 256 weights respectively, these require 62.93 MiB
per full scan. Moving them to 3.25 bits reduces that to 42.66 MiB.
The saving of 20.27 MiB is under 4% of the existing 514.72 MiB
three-bit tiles alone. This is a logical weight count, not a measured
DRAM rate. The original weights remain mapped for prompt batches.
Reaching 20% higher throughput requires cutting total time per token
by one sixth. Future weight experiments should target the large
feed-forward matrices already using the cache.
