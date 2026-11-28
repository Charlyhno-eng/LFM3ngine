# Terminal chat migration

The terminal application uses ncurses and opens the inference module and GGUF on the first question or model selection. Markdown and metrics render in the terminal loop, and generation runs on a worker thread. The migration was kept.

On a native Release build on the i7-1195G7, the median welcome-screen RSS was 2.93 MiB across five launches measured at three seconds in a 110 × 24 pseudo-terminal with `TERM=xterm-256color` and `C.UTF-8`. RSS readings were 3,000, 2,996, 3,000, 2,996 and 3,000 KiB. The mappings contained neither the inference module nor the model. The historical X11 welcome screen had a 2.77 MiB median under KWin.

A one-pair-per-prompt engine check on LFM3 1.7B Q4_K_M, 4,096 context tokens, four automatic threads, seed 2026 and 96 generated tokens gave identical output. The Mars story, Linux page cache and SQLite code returned 26.54 → 26.46, 26.41 → 26.45 and 25.94 → 26.33 tok/s. The harmonic mean was 26.29 → 26.41 tok/s.

A separate app comparison used Xvfb for GTK and a 180 × 31 pseudo-terminal, a preopened model and 256 output tokens. Three rotated runs per prompt gave these medians.

| Prompt | GTK | Initial terminal | Updated terminal |
| --- | ---: | ---: | ---: |
| Biocomputing | 27.00 | 26.48 | 26.43 |
| Linux page cache | 26.99 | 27.16 | 27.32 |
| SQLite task queue | 27.04 | 27.32 | 27.35 |
| Harmonic mean | 27.01 | 26.98 | 27.03 |

Text fingerprints and token counts agreed across the nine runs per prompt. Updating every 125 ms while streaming instead of every 80 ms and redrawing only changed response lines reduced terminal traffic from 46,687 to 35,766 bytes (23.4%). That refresh behavior was kept.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-migration-terminal-2026-11-28.md
```
