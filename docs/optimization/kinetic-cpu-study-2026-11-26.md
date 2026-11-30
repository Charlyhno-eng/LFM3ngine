# LFM3 and Kinetic on CPU

Compared LFM3ngine with Kinetic 0.1 on the i7-1195G7 using LFM3 1.7B Q4_K_M and natural story, Linux page-cache and code workloads. Sampling and backend differences produced different responses. Across two runs per workload, LFM3ngine reached 13.00, 13.04 and 12.76 tok/s. Kinetic with Shortlist reached 12.65, 12.75 and 12.90 tok/s. With RAD-1 enabled it reached 12.60, 13.10 and 13.05 tok/s. On the seeded story, RAD-1 went from 12.80 to 13.30 tok/s with approximately 1,279 MiB peak RSS, compared with LFM3ngine's 12.75 tok/s and 1,126 MiB.

On a long document, LFM3ngine reached 12.04 tok/s and 1,169 MiB peak RSS, compared with 11.30 tok/s and 1,233 MiB for Kinetic. Median process times were 21.05 and 27.70 seconds. LFM3ngine retained its backend. The report identified lower-cost block verification as a candidate for later tests.

[Live CPU benchmark and block verification](reference-cpu-2026-11-27.md)

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/etude-cpu-kinetic-2026-11-26.md
```
