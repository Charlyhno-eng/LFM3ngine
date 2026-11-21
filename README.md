# Mini Inference

Lightweight Linux chat for the local Ternary Bonsai 2 2B model. The default
model path is `model/Ternary-Bonsai-2-2B-PQ2_0.gguf`. Use `--model FILE` to
select a different path.

## Download the model

Download the GGUF from [Prism ML](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)
after cloning. Git ignores the 517 MB model file.

```sh
mkdir -p model
model_file=model/Ternary-Bonsai-2-2B-PQ2_0.gguf
curl -fL --retry 3 -o "$model_file.part" \
  https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/683f7be2629342a50987627b40881e54761a2430/Ternary-Bonsai-2-2B-PQ2_0.gguf &&
  printf '%s  %s\n' d5f01a4ecaf49239653308ee732ad1a0c5f802c0ddb997549fc7b694c8b45928 "$model_file.part" |
  sha256sum --check - &&
  mv "$model_file.part" "$model_file"
```

## Build and run

You need CMake 3.22 or later, C and C++ compilers, and network access during
initial configuration to fetch the backend. The GUI also requires pkg-config
and the GTK 3 headers (`libgtk-3-dev` on Debian and Ubuntu).

```sh
cmake -S . -B build-gtk-verified
cmake --build build-gtk-verified --target mini-inference --parallel 4
./build-gtk-verified/mini-inference
```

To build a terminal-only version with the Prism backend, run these commands.

```sh
cmake -S . -B build-cli-verified -DMINI_GUI=OFF -DMINI_IK=OFF
cmake --build build-cli-verified --target mini-inference --parallel 4
./build-cli-verified/mini-inference --low-memory --greedy --max-tokens 32 \
  --prompt 'Write a detailed story about an explorer visiting Mars. Include many details and dialogue.'
```

If CMake reports that the project has moved, configure a fresh build
directory with `-B`. The cache stores absolute paths.

## Response length

The chat asks the model to develop explanations and respect the requested
length. The default limit is 1,024 generated tokens per reply. Generation can
end earlier when the model finishes the answer. The conversation has a
4,096-token context by default. Use `--max-tokens N` and `--context N` to
change these budgets in either GTK or the terminal. With `--low-memory`, the
default context is 1,024 tokens.

In a 16-token IK run on the i7-1195G7, increasing the context from 1,024 to
4,096 tokens added about 36 MiB of peak resident memory.

## Measure throughput

The IK backend prioritizes distinct physical cores within the process's
allowed CPU set. With AVX-512 VBMI and four available cores, the repacked model
uses four workers. Flash Attention keeps the three-worker reduction order.
Machines with fewer available cores and builds without this SIMD path use up
to three workers by default. Use `--threads N` to tune the thread count.

```sh
./build-gtk-verified/mini-inference --greedy --context 4096 --max-tokens 384 \
  --prompt 'Write a detailed science fiction story about an explorer visiting Mars. Develop the characters, explore the landscape, and include dialogue. Write at least 1000 words.'
```

For repeated measurements, run `python3 tools/bench_decode.py build-gtk-verified/mini-inference`
from the repository root. Add `--reference /path/to/previous/mini-inference` to
alternate the binaries and verify their output. Use `--prompt` and `--seed` to
measure a particular conversation starter with sampling.

On the i7-1195G7, five completed pairs of 384-token runs with the command
above produced identical text. Median throughput rose from **51.92 to
53.79 tok/s (+3.6%)** against commit `cd4a218`. The ranges were 51.59–53.16
and 53.60–54.71 tok/s. Median time to first token went from 0.36 to 0.37 s.

In the preceding comparison, median throughput rose from **49.00 to 51.94 tok/s
(+6.0%)**. The first token arrived in 0.36 s, down from 0.41 s. Five
interleaved runs per version used the command above and the same PQ2_0
GGUF, system prompt, and 4,096-token context. The reference used the kernels
from commit `87f4f37` and three workers. The current build selected four
workers. Each run generated the same 384 tokens. Throughput is measured
between the first and last tokens.

A separate 1,024-token run per version produced identical text at 48.24
tok/s on the reference and 51.24 tok/s on the current build.

Across seven prompts, including a prompt longer than one prefill batch, the
reference and current build produced identical output in greedy mode and with
seed 2026. All 1,616 sampled token IDs and full-vocabulary logit checksums
matched with the same system prompt.

The compact layout reads 28 bytes per 128 weights in the tied output
projection, the FFN gate and up projections, and the recurrent block's joint
QKV projection. The IK R8 layout uses 34 bytes. The runtime packing retains
the original ternary values and FP16 scales.

## Optimization record

The compact kernel prefetches eight cache lines ahead. The four-worker Linux
x86-64 decode path publishes each worker's barrier arrival on a separate cache
line. Experiments also covered larger tiles, three-trit lookup tables, GFNI
sign correction, shared activation tables and multiple prefetch distances.
The three-trit layout reached 50.72 tok/s versus 52.06 for its reference.

The PQ2 projections occupy 436.6 MB in their active layouts, counting the
tied output once. Reading that volume per token at 100 tok/s would require
43.7 GB/s. A separate four-core sequential read of a 436.6 MB buffer reached
31.4–32.9 GB/s over six trials on this machine.

The latest exploratory runs used four workers and generations of 192 to 384
tokens on the i7-1195G7.

| Experiment | Result | Decision |
| --- | --- | --- |
| Compact recurrent projections | With the joint QKV projection added to the previous compact set, the median went from 51.59 to 52.52 tok/s. Adding the recurrent gate as well reached 52.23 tok/s. Two additional 384-token runs went from 52.40 to 53.15 tok/s with compact QKV at four workers. | Pack the joint QKV projection. |
| Four trits with 16-bit table lookups | 47.38 tok/s versus 51.89 with the five-trit kernel in the same sweep. | Retain five trits per byte. |
| Share the lookup across adjacent tiles | Two tiles reached 50.82 tok/s and four reached 46.43 tok/s. | Stream one tile at a time. |
| Fuse FFN gate and up, or prepare lookups using packed byte multiplies | Fusion reached 52.15 tok/s. Packed byte multiplies reached 51.93 versus 51.63 in a separate sweep. | Retain the existing kernel. |

The GGUF contains 32.5–32.8% zero weights across its PQ2_0 projections. The
BITCOS storage layout becomes smaller than five-trit packing above 37.5%
zeros. The model publisher reports that draft-head speculation was slower on
everyday prompts for this model and ships it without a draft head.
[BITCOS paper](https://arxiv.org/abs/2609.16338),
[Prism model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf#speculative-decoding).

### Compact FFN experiments

In the previous three-worker comparison, vectorized lookup preparation and
compact packing of gate and up raised the median from **48.09 to 48.92 tok/s
(+1.73%)**. Five interleaved 128-token runs per version used the same PQ2_0
GGUF, with commit `335170a` as the baseline. Time to the first token rose
from 0.22 to 0.28 s. Across five prompts in greedy mode and with seed 2026,
all 1,280 token IDs and their full-vocabulary logit checksums matched at
three threads.

| Experiment | Result | Decision |
| --- | --- | --- |
| Thread sweep with the original attention schedule | Two threads reached 44.24 tok/s and four reached 50.35–50.57. Five, six, and eight reached 47.22, 47.11, and 43.42 respectively. Four threads produced a different greedy token sequence from three on the Mars prompt. | The current four-worker schedule keeps the reference attention reduction order. |
| Compact FFN gate and up with SIMD lookup preparation | Around 51.3–51.8 tok/s in exploratory four-thread runs. The earlier scalar preparation cost too much on intermediate layers. | Pack the gate and up projections. |
| Compact FFN down or all eligible projections | Compact down alone reached 48.98 tok/s. Compacting all eligible projections reached 52.00 on the short prompt. On a long prompt, that variant took 2.79 s to the first token, versus 1.94 s with compact gate and up at a similar decoding rate. | Keep the existing IQK layout for down. |
| VNNI loop restructuring, GFNI unpacking, and software prefetch | The fastest variants stayed within ordinary run-to-run variation. Prefetching internal weights reduced throughput in exploratory runs. | Keep the existing internal IQK kernels for other projections. |

### Earlier measurements

A previous three-run comparison on this processor reported **23.17 to
24.50 tok/s** at each version's defaults. Median time to first token was
0.28 to 0.33 s. The experiments below include runs with varying background load.

| Experiment | Result | Decision |
| --- | --- | --- |
| IK thread count and affinity | Tested 2–8 threads. Three threads reached 24.5–24.8 tok/s in later runs, versus 23.5 at four, 23.6 at two, and lower rates at five, six, and eight. The eight-thread run overlapped a build. Pinning alone showed small, variable gains. | Keep three threads by default and prioritize distinct allowed cores. |
| AVX2 logit scan | Identical output in a fixed-seed, 96-token comparison at three threads. End-to-end timings were close to the scalar scan. | Keep the SIMD scan and scalar fallback. |
| Qwen 3.5 M-RoPE positions | The IK path read four position sections from a buffer holding one. Supplying all four fixed the out-of-bounds access. GTK context reuse and a single-CPU run passed. | Keep the correctness fix. |
| Five vs. four trits per byte in the tied output projection | The four-trit variant used 34 bytes per 128 weights versus 28 and was slower overall. Greedy outputs matched at the same thread count after the M-RoPE fix. | Keep the five-trit layout. |
| Four independent AVX-512 VNNI accumulators | Greedy outputs matched. At three threads, runs reached 24.37–24.42 tok/s versus 24.11–24.31 with the previous kernel and CPU affinity. Four-thread results overlapped. | Drop the extra kernel patch. |
| Compact packing across the feed-forward layers | Packing gate, up, and down weights caused the fused up/gate operation to abort. Packing only the down projection ran, but scored 21.41 tok/s in one trial versus 24.78 for the reference run and increased first-token latency from 0.32 to 0.46 s. | Keep compact packing limited to the tied output. |
| PTQ1_0 on CPU | The denser model reached 18.53 tok/s and 0.51 s to first token at three threads. | Keep PQ2_0 as the default model. |
| Prism Vulkan on Intel Iris Xe | Full PQ2_0 offload reached 8.44 tok/s and 2.99 s to first token. PTQ1_0 did not finish within the 40-second test window. | Keep CPU inference on this machine. |
| Low-memory mode and headless Prism | Both IK and Prism generated valid replies in their low-memory smoke tests. The short replies cannot establish sustained throughput. | Keep this mode available for memory-constrained systems. |

## GTK accessibility bus warning

If GTK reports a missing `at-spi/bus_0` socket in a systemd desktop session
with AT-SPI, restart the user service and relaunch the chat.

```sh
systemctl --user restart at-spi-dbus-bus.service
gdbus call --session --dest org.a11y.Bus --object-path /org/a11y/bus --method org.a11y.Bus.GetAddress
```
