# Last-push comparison for Q8_0 attention

This experiment compares the exact source at `origin/main` (`f88971b`) with
the working version at the start of the test. The working version adds a
shared exponential across two cache positions, fuses their weighted-value
updates, and uses 32-position tiles in the wide attention path. The pushed
version uses one position at a time and 256-position tiles.

Both versions were rebuilt with CMake Release, GCC 13 and native CPU
instructions. All runs used the LFM3 1.7B Q4_K_M GGUF passed explicitly to
`LFM3ngine-bench`, a 32,000-token Q8_0 context, and four threads on four
physical i7-1195G7 cores (`taskset -c 0-3`). The laptop was on AC. The
GGUF was warmed in the filesystem cache and desktop applications were
running. Each run opened a new model and generated three natural replies.
The two builds used the same prompts, seed and token cap within each
scenario. Paired runs alternate which version goes first.

| Scenario | Opening question | Follow-ups | Seed | Tokens per reply cap | Pairs |
| --- | --- | --- | ---: | ---: | ---: |
| Short | C synchronization and a task queue | Worker shutdown and Linux deadlock diagnosis | 412 | 192 | 3 |
| 7,293 input tokens | Acceptance tests for responsiveness and memory using engineering reports | Slowdown diagnosis and an example operator report | 922 | 160 | 2 |
| 13,339 input tokens | Acceptance protocol for PC and embedded hardware using engineering reports | Recall an inventory detail and define regression criteria | 7012 | 160 | 2 |

Decode throughput is timed from the first sampled token through the last.
First-token time includes prompt processing from the start of the turn,
with the model already open. Whole-run time includes model opening and
all three turns. Opening input token counts exclude chat formatting.

## Separate-process comparison

| Scenario | Pair | Decode throughput by turn, pushed → working (tok/s) | First token, opening (s) | Whole run (s) |
| --- | ---: | --- | ---: | ---: |
| Short | 1 | 23.38 → 23.81, 24.55 → 20.64, 25.29 → 22.43 | 0.66 → 0.67 | 24.99 → 27.22 |
| 7,293 tokens | 2 | 27.76 → 28.22, 27.68 → 28.24, 28.34 → 28.29 | 32.18 → 32.79 | 50.49 → 50.99 |
| Short | 2 | 29.60 → 30.14, 32.13 → 31.12, 32.05 → 31.74 | 0.55 → 0.59 | 19.56 → 19.72 |
| 13,339 tokens | 1 | 21.57 → 25.39, 21.34 → 25.86, 21.67 → 27.32 | 69.20 → 66.71 | 94.06 → 87.38 |
| Short | 3 | 29.92 → 30.21, 31.03 → 30.92, 30.23 → 31.89 | 0.61 → 0.55 | 20.15 → 19.68 |
| 7,293 tokens | 1 | 27.65 → 26.74, 27.12 → 28.71, 26.93 → 27.17 | 32.18 → 32.58 | 50.94 → 51.14 |
| 13,339 tokens | 2 | 26.23 → 26.35, 25.53 → 23.88, 26.21 → 22.56 | 68.31 → 65.95 | 89.13 → 88.22 |

| Scenario | Median paired decode change | Median first-token time (opening) | Median whole-run time |
| --- | ---: | ---: | ---: |
| Short | -0.35% | 0.61 → 0.59 s | 20.15 → 19.72 s |
| 7,293 tokens | +1.27% | 32.18 → 32.69 s | 50.72 → 51.06 s |
| 13,339 tokens | +9.08% | 68.75 → 66.33 s | 91.59 → 87.80 s |

The answers in all 21 paired turns match byte for byte. Peak RSS changes
range from −36 to +296 KiB per paired run. The first short pair had
substantially more activity on the four sibling hardware threads than the
two later pairs. In the first long pair the working build was faster on
all three turns, with less sibling activity. Reversing the long pair
produced slower working-build follow-ups. The raw long-history median
includes that spread.

These kernels execute in the split-KV path for a single query token.
Multi-token prompt processing follows the same code in both builds.
The measured first-token and whole-run times include system variation
during prompt processing.

## Decode comparison within the same inference run

A temporary benchmark binary alternates three versions of the attention
kernel after the first token. The third version is the local baseline
that already shared the exponential. It uses separate weighted-value
updates and 256-position tiles. Comparing it with the working version
isolates the two subsequent changes as a group.

The benchmark switches kernels every six generated token intervals. Each
round executes all three kernels and then executes them in reverse order.
The starting kernel rotates between rounds. Each comparison uses the
time for 12 token intervals per kernel and the median change across
complete rounds. This reduces the time between observations and limits
the effect of changes in the desktop workload. It still measures
different positions in the same response, so the results carry sampling
and scheduling variation.

| Scenario | Last push → shared exponential only | Last push → working | Shared exponential only → working | Working faster than last push |
| --- | ---: | ---: | ---: | ---: |
| Short | −1.85% | −0.48% | +0.76% | 7/15 rounds |
| 7,293 tokens | +0.73% | +2.46% | +1.08% | 8/12 rounds |
| 13,339 tokens | +4.10% | +3.90% | +0.20% | 11/12 rounds |

The three transcripts match the separate-process results byte for byte.
The short chat stays below the 4,096-position dispatch threshold for the
wide kernel. The longer chat shows a modest decode gain over the pushed
version in 11 of 12 rounds. Most of the gain there is already present
with the shared exponential. The two later changes together measure
+1.08% and +0.20% in these medium and long cases respectively.

The working kernel is retained. The controlled measurements confirm a
decode benefit for the two histories where it is active, with a much
smaller change attributable to the last two edits at 13,339 tokens. The
separate builds show little difference in short-chat responsiveness.
