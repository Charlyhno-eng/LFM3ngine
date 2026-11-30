# LFM3 prefill and decode throughput

The tests start with the `da155c3` commit and use only `LFM3-1.7B-Q4_K_M.gguf`. They are
performed in series on a Core i7-1195G7 on Linux 6.8.0-147, on mains power, with the CPU
profile `balance_performance` and the GGUF pages already cached. Binaries use llama.cpp
b11960 and GCC 13.3 as native release. The reference uses four threads, 512 token
batches and cat sampler.

The prefill throughput divides the number of tokens transmitted by time spent in `commit`,
which processes the prompt by batch. This number includes dialog markers and system
message on the first turn. The decoding rate measures the intervals between the first
and last token generated. The peak RSS comes from GNU time. Text checks compare the full
byte output for byte.

## Batch size and CPU settings

The two documentary requests use the architecture notes alone, then the architectural
notes and the Linux guide. They contain 696 and 2,268 tokens after formatting and
produce 64 tokens, with seeds 2026 and 711. The context budget is 4,096 tokens with
cache F16. Each series starts and ends with the reference. The order of the variants is
reversed between the two requests. The deviations are calculated from the median of the
two reference passages in the series.

| Strategy | Prefill at 696 tokens | Prefill at 2,268 tokens | Decision |
| --- | ---: | ---: | --- |
| Reference | 242.42 tok/s | 225.77 tok/s | — |
| Lots of 256 | 237.51 tok/s (−2.02%) | 219.35 tok/s (−2.85%) | Dropped |
| Lots of 1,024 | 246.30 tok/s (+1.60%) | 225.96 tok/s (+0.08%) | Dropped |
| Six threads in prefill | 252.67 tok/s (+4.23%) | 221.59 tok/s (−1.85%) | Dropped |
| Eight threads in prefill | 235.23 tok/s (−2.96 per cent) | 219.30 tok/s (−2.87 per cent) | Dropped |
| VNNI micro core in 4-line bands | 244.55 tok/s (+0.88%) | 215.77 tok/s (−4.43%) | Dropped |
| VNNI micro core in bands of 16 lines | 243.66 tok/s (+0.51%) | 223.78 tok/s (−0.88 per cent) | Dropped |

The batches of 256 save about 27 MiB at the peak RSS in both trials. The batches of
1,024 add 24 and 54 MiB. To six threads in prefill, the cumulative CPU time of both
phases increases from 20.61 to 26.31 s for the first request and from 49.80 to 70.59 s
for the second. The decoding uses four threads in all cases. The outputs of both series
are identical.

## Projections during decoding

The science fiction narrative, the explanation on Linux memory pages and the design of a
SQLite file each produce 160 tokens with seeds 711, 2026 and 17 respectively. The
measurements follow the same protocol with two references per set. The current
distribution assigns contiguous ranges to the workers and leaves them the last eighth to
share.

| Strategy | Linux, tok/s | Story, tok/s | SQLite, tok/s |
| --- | ---: | ---: | ---: |
| Reference | 28.69 | 28.48 | 28.17 |
| Last quarter distributed dynamically | 28.38 (−1.06 %) | 28.34 (−0.47 %) | 28.78 (+2.17 %) |
| Fully static ranges | 29.11 (+1.48 %) | 28.81 (+1.18 %) | 27.67 (−1.77 %) |
| First Q8_K SIMD Quantification Prototype | 28.39 (−1.03 %) | 28.59 (+0.40 %) | 28.77 (+2.13 %) |

The current distribution is maintained. Each variant produces the same answers as the
reference and the peak RSS vary by less than 1 MiB. The first Q8_K prototype also deals
with the two documents in the previous section at 249.73 and 231.76 tok/s (+3.01% and
+2.65%).

## VNNI tiles during prefill

One prototype removes the weight correction calculation that Q6_K's AVX-512 VNNI path
ignores. Another doubles the calculation of Q4_K offsets with `VPDPWSSD`. Both
operations are independent. Documentary instructions remain the same with 711 and 17
seeds. Each measure compares the variant to the median of the two reference passages in
its series.

| Strategy | Prefill at 696 tokens | Prefill at 2,268 tokens |
| --- | ---: | ---: |
| Reference | 238.80 tok/s | 225.91 tok/s |
| Withdrawal of unused correction | 223.59 tok/s (−6.37%) | 228.20 tok/s (+1.02 %) |
| Offset treated in pairs | 241.80 tok/s (+1.26 %) | 237.12 tok/s (+4.96 %) |
| Withdrawal of correction and offsets by pairs | 236.75 tok/s (−0.86%) | 239.34 tok/s (+5.95 %) |

The answers are identical on the six comparisons and the peak RSS varies by less than 1
MiB. The removal of the correction and its combination with the offsets in pairs are
excluded. The decoding measurements on these responses of 64 tokens vary up to 7.62% in
the same series while these prototypes intervene during the prefill.

Four additional pairs alternate the reference and offsets in pairs. The table shows the
median of the two passages by length. Seeds are 17 and 2026 to 696 tokens, then 2026 and
711 to 2,268 tokens.

| Prompt | Prefill, tok/s | First token, s | Total length of the process, s |
| --- | ---: | ---: | ---: |
| 696 tons | 223.34 → 231.93 | 3.12 → 3.01 | 5.65 → 5.54 |
| 2,268 tons | 223.30 → 232.36 | 10.17 → 9.77 | 12.81 → 12.43 |

The median prefill match gain is +4.06 % (+9.06 tok/s), with four out of four wins
(+2.74 % to +4.97 %). The decoding measures -0.38 tok/s as a median pair difference in
this series. The total duration declines in the four pairs (−2.77% in the median). The
peak RSS varies by less than 0.11 MiB and the responses are identical.

The engine processes the Q4_K and Q5_K offsets in pairs on the AVX-512BW/VNNI path of
the tiles. Each offset holds on six bits and each sum of 32 signed activations holds on
16 bits. The entire scalar product of the pair gives the same total 32 bits as two
separate multiplications. Floating operations that depend on it keep their order. A
direct control compares 144 products of Q4_K, Q5_K and Q6_K matrices to the reference,
with lots from 1 to 512 tokens and partial tile ends. All results match bit for bit.

The first built integration used an incomplete SIMD mask. After correction, the final
build reproduces the 144 reference results and the four responses below. These pairs
alternate the order of passage on four fixed physical cores (CPU 0 to 3). Short
applications generate 160 tokens and documentary requests 128.

| Prompt | Prefill, tok/s | Decoding, tok/s | Total length of the process, s |
| --- | ---: | ---: | ---: |
| Linux, 129 tokens | 183.99 → 189.81 | 26.65 → 26.22 | 6.95 → 7.03 |
| Maintenance, 696 tokens | 242.26 → 252.84 | 26.91 → 27.00 | 7.89 → 7.73 |
| Taking charge, 2,268 tokens | 222.10 → 232.18 | 26.66 → 25.84 | 15.27 → 14.96 |
| Story, 139 tokens | 178.69 → 188.46 | 26.87 → 26.39 | 6.99 → 7.06 |

The four pre-fills accelerate. The delay in the first token of the 2,268 tokens document
decreases from 10.22 to 9.77 s. The total length of time on both documents decreases and
increases by about 0.08 s on both short requests. The peak RSS varies by less than 1
MiB.

## Quantification of activation Q8_K

The second version of the SIMD quantization detects non-finite values and unusual
rounding modes to resume the scalar path. A direct control compares 299,604 blocks to
the reference quantizer, including equal entries of maximum opposing signs, null blocks
and unfinished values. The blocks produced correspond bit for bit.

The six alternating pairs cover prompts from 129 to 3,753 tokens with budgets F16 of
4,096 and Q8_0 of 8,192 tokens. The generation limit ranges from 64 to 160 tokens with
seeds 17, 711 and 2026. The answers are identical. The prefill gains +1.83 % in the
paired median (−7.74 % to +11.18%). The decoding of the first turn gains +1.41 tok/s in
the median, with differences ranging from +0.02 to +5.12 tok/s. In the second turn of
the Q8_0 scenario, decode throughput falls from 27.41 to 26.44 tok/s. The variability
between passages causes control over four physical cores.

This check takes up the two documentary requests with two references and two variants
per request, on CPU 0 to 3. The prefill increases from 227.28 to 230.96 tok/s to 696
tokens and from 223.94 to 227.47 tok/s to 2,268 tokens. The four variants gain between
1.52% and 1.69% against their serial reference. The decoding remains variable on these
responses of 48 tokens. The engine retains this vectorization for its prefill gain. It
intervenes in the conversion of activations to Q8_K with AVX-512, regardless of the
format of the cache of attention.

## Effect of both changes

The binary combining the two kernels holds the same affinity. Pairs have alternate order
and use 128 token limits for documents and 160 for short requests.

| Prompt | Prefill, tok/s | Decoding, tok/s | Total length of the process, s |
| --- | ---: | ---: | ---: |
| Linux, 129 tokens | 181.71 → 192.92 | 27.07 → 26.80 | 6.87 → 6.89 |
| Maintenance, 696 tokens | 242.15 → 259.45 | 26.38 → 26.01 | 7.97 → 7.86 |
| Taking charge, 2,268 tokens | 234.28 → 238.19 | 26.35 → 26.40 | 14.80 → 14.63 |
| Story, 139 tokens | 185.41 → 196.01 | 27.50 → 28.00 | 6.82 → 6.69 |

The four prefills gain from 1.67% to 7.15%, with a median paired of +5.94 % (+10.90
tok/s). The decoding ranges from -0.37 to +0.50 tok/s (median -0.11 tok/s).The confirmed
gain concerns the prefill. The texts correspond byte for byte and the peak RSS varies by
less than 1 MiB.

The final CMake build reproduces the 144 matrix products, the 299,604 quantized blocks
and the responses of the last two controls. On these two pairs with fixed affinity, the
prefill increases from 244.00 to 259.46 tok/s (+6.34%) for the 696 tokens document and
from 190.46 to 198.40 tok/s (+4.17%) for the narrative. The decoding increases from
26.97 to 26.29 tok/s and from 26.83 to 26.39 tok/s, respectively. The entire process
duration varies from −0.04 and +0.07 s. These measures distinguish the prefill gain from
the generation throughput, which remains variable.

Both specialized sources also compile with AVX2 without AVX-512. The application passes
a question, follow-up and new question after `/new` at budgets of 4,096 and 8,192
tokens. The home screen displays a RSS of 2,844 KiB before loading the module and model.

## Reproduction

The session's JSONL scripts, prototypes and measurements can be found in
`/tmp/mini-prefill-decode.DQXhBE`. To reconstruct variants from the `da155c3` reference,
configure the `build` folder with Ninja as Release. The scripts take over the
compilation commands of this folder, add a chronometer around `commit` and explicitly
pass the GGUF to the benchmark. Launch the series one after the other from the
repository root.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target LFM3ngine-bench --parallel 4
study=/tmp/mini-prefill-decode.DQXhBE
python3 "$study/build.py"
python3 "$study/run.py" screen > "$study/screen.jsonl"
python3 "$study/run.py" tiled > "$study/tiled.jsonl"
python3 "$study/run.py" confirm-prefill q8exact > "$study/q8exact.jsonl"
python3 "$study/run.py" confirm-tiled > "$study/minpair-confirm.jsonl"
MINI_STUDY_CPUSET=0-3 python3 "$study/run.py" pinned q8exact > "$study/q8exact-pinned.jsonl"
python3 "$study/summarize.py" screen.jsonl tiled.jsonl q8exact.jsonl minpair-confirm.jsonl
```

For integration series, the instrumented binaries are linked to libraries produced by
the CMake build. `production.jsonl`, `combined.jsonl` and `final-bench.jsonl` files
retain these measurements.
