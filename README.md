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

## Measure throughput

On x86-64, the default build uses IK with three CPU threads and prioritizes
distinct physical cores within the process's allowed CPU set. Use
`--threads N` to tune the thread count for your hardware.

```sh
./build-gtk-verified/mini-inference --greedy --max-tokens 128 \
  --prompt 'Write a detailed story about an explorer visiting Mars. Include many details and dialogue.'
```

On the i7-1195G7, the median of three runs rose from **23.17 to 24.50 tok/s**
with the same PQ2_0 GGUF and each version's default settings. Throughput
excludes model loading and time to first token. Median time from prompt
submission to the first token rose from 0.28 to 0.33 s.

## Optimization record

These results apply to the tested i7-1195G7 desktop session. The table
includes exploratory runs with varying background load. Only the comparison
above used three interleaved runs per version with the same benchmark.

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
