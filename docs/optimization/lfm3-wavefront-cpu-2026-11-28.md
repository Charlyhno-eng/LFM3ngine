# Wavefront-inspired CPU block decoding

Compared DSpark, two-position rank-512 calibration and four-position refinement with the LFM3 1.7B Q4_K_M baseline using native Release and llama.cpp b11960. A grouped verification prototype reduced four-position verification times from 70.71–77.83 to 49.33–51.42 ms and two-position times from 46.09–48.57 to 41.32–42.15 ms.

| 144-token reply | Baseline | DSpark, width 3 | Rank 512, width 2 | Refined rank 512, width 4 |
| --- | ---: | ---: | ---: | ---: |
| Polar observatory story | 27.18 | 19.00 | 21.88 | 17.45 |
| Linux page cache | 27.31 | 20.00 | 22.14 | 18.28 |
| SQLite task queue | 27.18 | 29.59 | 28.17 | 26.38 |

Rates are in tok/s and each value is a median of three runs. Peak RSS rose from 1,125–1,126 MiB to 1,527 MiB for DSpark, 1,475 MiB for rank 512 and 1,480–1,481 MiB for refinement. A 384-token check with seed 2041 confirmed the story slowdown. The calibrated projection reduced memory overhead yet aggregate throughput remained 12.8% below the baseline. All prototypes were dropped. The historical report records the paths to the experimental patch, data and checkpoints if those local artifacts are still available.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-wavefront-cpu-2026-11-28.md
```
