# Reducing prediction drift in the 32-weight CPU cache

## Method

The [wide cache](lfm3-wide-decode-2026-12-12.md) changed the model's
predictions even with unchanged chat instructions and sampling. Keep the
same GGUF, prompt, sampler, vocabulary path and stop conditions. Measure
both the probability of recorded text and the actual shape of free replies.

Use the [full-logit protocol](lfm3-q3-decode-2026-12-12.md#quality)
on four 256-token continuations. The files are the Linux guide, C sampler
and architecture guide at 9edbc31 and the local Debian GPL-3 license.
Each starts a fresh conversation. These are development samples.
Perplexity is computed from pooled negative log likelihood. Hits count
how often the most likely token equals the actual token. Agreement
measures how often the top choice matches the uncompressed model,
including where both are wrong.

## Experiments

For each output row, accumulate the dot product of the weight residual
(original minus reconstructed) with 80% of the mean input from the first
prompt batch. Initialize the row accumulator with that correction on
each subsequent single-token projection. The damping limits how strongly
a particular prompt affects later turns. A single-vector or unsupported
calibration batch gives zero correction. Store one float per row after
the packed tiles. Workers own complete rows, and the existing cache
reset releases both arrays.

On the first 512 tokens, the wide cache gave 15.84 perplexity with 252
hits. Changing the quantizer grid by a quarter step gave 17.35 and 225.
Multiplying compressed projections by 1.02 gave 15.62 and 253.
Using input energy plus a 5% floor in place of RMS weighting gave
15.50 and 250. Combining the latter two changes and keeping all attention
projections at GGUF precision gave 14.91 and 249. The rows below compare
the mean correction alone, with both energy weighting and the 1.02
factor, and with all three changes.

Each cell before the agreement column gives perplexity / hits.

| Version | Linux | C11 | Architecture | GPL | Pooled | Agreement (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 31.83 / 89 | 5.87 / 164 | 17.08 / 128 | 8.11 / 137 | 12.68 / 518 | 100 |
| Wide | 35.34 / 95 | 7.10 / 157 | 19.64 / 122 | 12.90 / 131 | 15.88 / 505 | 76.86 |
| Mean + energy + scale | 33.49 / 95 | 6.56 / 154 | 18.73 / 128 | 11.77 / 126 | 14.84 / 503 | 75.78 |
| Also protect attention | 33.67 / 90 | 6.39 / 156 | 18.91 / 125 | 10.90 / 124 | 14.51 / 495 | 77.44 |

## Natural replies

Warm LFM3 1.7B Q4_K_M on i7-1195G7, native Release, four workers
on CPUs 0–3, 32K capacity, seed 412. Use the normal benchmark sampling
path with a 768-token ceiling. Compare two short-context prompts.

- Pourquoi certaines villes sont-elles plus chaudes que la campagne en été ? Explique-le à quelqu’un qui découvre le sujet.
- Raconte l’histoire d’une personne qui trouve une lettre oubliée dans un livre de bibliothèque.

| Version | Explanation tokens / tok/s | Story tokens / tok/s |
| --- | ---: | ---: |
| Original | 395 / 26.59 | 374 / 25.84 |
| Wide | 414 / 34.18 | 597 / 35.21 |
| All attention protected with corrections | 439 / 32.72 | 400 / 33.76 |
| Retained | 454 / 33.88 | 639 / 34.20 |

Keep the mean correction plus energy weighting and 1.02 scaling with
the same matrix selection as the wide cache. Protecting all attention
projections reduced throughput and produced an implausible claim that
cities can be two to five times hotter. The new explanation breaks out
numbered headings, paragraphs and examples. The story still contains
awkward phrasing such as “une page jaillissante”. The wide cache gave
longer replies than the original in these two cases. These samples
cannot establish a general change in length or literary quality.

Timing is indicative only. Original and wide were run in opposite
orders for the two prompts. The retained build ran afterwards. Host
load differed from the previous report. No new long-history run.
A two-block scalar check with the correction vector equal to the test
input recovered the original weighted sums times 1.02 within 5e-5 under
ASan and UBSan.
