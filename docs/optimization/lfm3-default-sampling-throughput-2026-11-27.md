# Decode throughput with default sampling

Kept bounded exact logit shortlisting for the 50-way, temperature 0.1 sampler with a 64-token repeat penalty window. The shortlist keeps at least 50 candidates even if every penalized token falls out. It falls back to the full sampler if the cutoff cannot be proved or if ties could change the sample. The default temperature and random draw use llama.cpp.

The four-thread native Release tests used LFM3 1.7B Q4_K_M and compared natural Mars, Linux page-cache and LRU code replies. Indexing penalty checks alone improved medians from 23.95 to 24.32, 23.90 to 24.20 and 23.56 to 24.33 tok/s. The final shortlist improved its paired reference medians from 23.74 to 24.50, 23.86 to 24.41 and 23.65 to 24.30 tok/s. First-token medians stayed within 0.005 seconds of the reference in the final test. The exact shortlist was integrated. Indexing alone and other CPU kernel trials were superseded or dropped.

The original measurement log includes the full trial tables and exact prompt text.

```sh
git show ed934b3:docs/optimization/lfm3-debit-par-defaut-2026-11-27.md
```
