# Benchmarking

Run the commands from the repository root with the path to a local GGUF. Configure
without GTK using `-DMINI_GUI=OFF` if the benchmark machine has no desktop.
Use the same backend for paired runs unless the backend is the variable
being measured.

```sh
cmake --build build-gtk-verified --target mini-inference-bench --parallel 4
./build-gtk-verified/mini-inference-bench --model "/path/to/LFM3-1.7B-Q4_K_M.gguf" \
  --greedy --context 4096 --max-tokens 384 \
  --prompt 'Write a detailed science fiction story about an explorer visiting Mars. Develop the characters, explore the landscape, and include dialogue. Write at least 1000 words.'
```

For repeated measurements, run `python3 tools/bench_decode.py build-gtk-verified/mini-inference-bench --model "/path/to/model.gguf"`
from the repository root. You can also supply the path in `MINI_MODEL`.
Add `--reference /path/to/previous/mini-inference-bench` to
alternate the binaries and verify their output. Use `--prompt` and `--seed` to
measure a particular conversation starter with sampling.

The script alternates which binary runs first. It reports the median and
range of decode throughput and the median time to first token. Decode
throughput measures the interval between the first and last generated tokens.
First-token latency starts after model loading and includes prompt processing.
The script checks that response text and token counts match by default.

Keep the same GGUF, prompt, context, sampling mode, thread count and CPU
conditions in a pair. Record both revisions, the model, build configuration,
requested and actual token counts, paired medians and ranges, output agreement,
and the decision in the [optimization record](README.md#optimization-record).
Include peak RSS and first-token latency when relevant. Compare within each
pair of builds under the same load because this machine has shown substantial
variation between sessions. Keep baseline binaries before editing the code.
For older revisions that predate `mini-inference-bench`, use the historical
`mini-inference` binary if it accepts the same benchmark flags.

## Full vocabulary comparison in Bonsai revisions

To isolate shortlist selection on a revision that includes it, build a reference with
the call to `mini_ternary_enable_shortlist` in `mini_open` disabled. This
retains the same packed weights and kernels. Use a separate checkout and build
directory for the reference. The script can allow output differences between
binaries while still checking repeatability within each binary.

```sh
python3 tools/bench_decode.py build-gtk-verified/mini-inference-bench \
  --model "/path/to/model.gguf" \
  --reference /path/to/full-vocab/mini-inference-bench --allow-output-differences \
  --runs 5 --tokens 384 --threads 4
```

Use both open-ended and repetitive prompts for prompt lookup changes. Output
agreement on a few prompts is a regression check. It gives limited evidence
about quality when a change alters token selection across longer generations.
