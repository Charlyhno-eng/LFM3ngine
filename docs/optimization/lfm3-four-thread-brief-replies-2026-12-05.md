# First-token latency with four threads

The engine builds its two-bit vocabulary projection directly from the Q6_K
blocks. The AVX-512 preparation multiplies the signed quantized values by their
integer scales and converts the results to floats for the existing fit. The
result after applying the original half-precision scale fits exactly in a
float for finite weights.
This removes the intermediate 2,048-float row and keeps the original lane
order and fitting arithmetic. An offline audit of all 1,024,000 blocks of the
model's vocabulary matched both the packed codes and their scales byte for
byte.

## Benchmark setup

Linux, Core i7-1195G7, GCC 13.3 native Release, llama.cpp b11960 and an already
cached LFM3 1.7B Q4_K_M GGUF. Four inference workers used the normal CPU
affinity. The context capacity was 32,000 with a Q8_0 cache. The reference
included the existing four-thread fast vocabulary projection. `LFM3ngine-bench`
used the default chat sampler with seed 412. Each benchmark process loaded its
own model and was run in reference, candidate, candidate, reference order.
First-token latency includes prompt evaluation on the loaded engine. Total
elapsed time includes program startup, model loading and the complete reply.

## Brief replies

| Workload | Tokens | First token, before → after | Total time, before → after | Decode, before → after |
| --- | ---: | ---: | ---: | ---: |
| Why the sky looks blue | 36 | 0.48 → 0.42 s | 1.785 → 1.725 s | 33.44 → 33.29 tok/s |
| Odd-number check in C11 | 72 | 0.49 → 0.43 s | 2.865 → 2.805 s | 33.06 → 33.13 tok/s |
| Opening scene in a snowstorm | 51 | 0.50 → 0.43 s | 2.260 → 2.185 s | 33.21 → 33.39 tok/s |

The paired runs returned identical text and peak RSS changed by less than
0.5 MiB. The initial token was 12–14% faster and the whole response took
2.1–3.4% less time. Steady-state generation rates stayed within 0.6%.

The application loaded the rebuilt engine with no launch arguments and
reported four threads. For the same 42-token answer, its first-token time
went from 0.49 to 0.43 s. A follow-up in the loaded chat took 0.15 s to its
first token in both runs. `/new` reset the context to zero tokens. Startup
RSS was 2.2 MiB in both runs with the model unloaded. The faster vocabulary
initialization is kept in the application.

## Long conversation check

Two alternating pairs used a rollout prompt with 15,674 characters of project
reports and a follow-up that retrieved facts from those reports. Both turns
were capped at 160 generated tokens. All four transcripts matched byte for
byte. Total elapsed time was 27.04 and 30.15 s for the reference and 27.70 and
26.31 s for the candidate. The first-turn decode rates were 32.38 and 24.77
tok/s for the reference and 32.21 and 32.31 tok/s for the candidate. The
follow-up rates were 32.28 and 28.94 versus 32.26 and 32.27 tok/s. The
reference slowed during the second pairing, so this check establishes text
equivalence without attributing a sustained decode gain to initialization.

## Other trials

Fixing CPU affinity to four physical cores measured 29.64 and 30.13 tok/s on
the Linux memory explanation. The bracketing runs with default affinity
measured 30.10 and 30.01 tok/s. The application leaves affinity to the caller.

Filtering approximate vocabulary scores with an extra vectorized batch scan
gave 29.76, 30.45 and 26.30 tok/s on the Linux, C11 and prose prompts, against
30.01, 28.21 and 29.41 tok/s on the build with just the initialization change.
The mixed results gave no basis to keep the additional decode code. Exiting
the scale fit on the first repeated value also gave no consistent latency
improvement. The ext4 mapping of the GGUF returned `EINVAL` for
`MADV_COLLAPSE` and remained on 4 KiB pages.

The raw measurements and vocabulary audit are in `/tmp/lfm3-four.Qdb7JZ`.
