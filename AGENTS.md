# Mini Inference

## Project goal

Run the local LiquidAI LFM3 1.7B text model (Q4_K_M GGUF) in a lightweight Linux chat for IoT hardware. The application is written in C11, runs in the terminal, and calls llama.cpp through its C API.

Keep RAM usage as low as possible, especially at the terminal welcome screen. Defer loading the inference engine and opening the model until the user submits a question or chooses a GGUF.

## Current behavior

- The user can queue the first question while the model loads. Responses stream as they are generated, generation can be stopped, and the context is reused across turns.
- The interface reports tokens per second, resident memory, and process CPU usage.
- The application takes no launch arguments. Use interactive chat in a terminal or redirect input and output for scripting. Use the separate `mini-inference-bench` target for performance experiments.
- Run model performance experiments only with LFM3 1.7B Q4_K_M.
- Optimize single-conversation decode throughput in tokens per second on natural responses. Use ordinary prompts such as explanations, prose, and code. Exclude forced repetition workloads and optimizations whose benefit depends on repeated phrases.

## Local testing

- The default local model is `/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf`. Use `/model <path>` to switch files and `MINI_MODEL` to override the default. Pass the test model explicitly with `--model` to `mini-inference-bench`.

## Documentation

- Keep the root `README.md` limited to the project title, a brief description, the launch command, and the installation commands. Put the launch command before the installation commands.
- Store all other project documentation as Markdown under `docs/`.
- Use the [documentation index](docs/README.md) to find the Linux usage and architecture guides.
- Store all performance and optimization documentation under `docs/optimization/`. Record what changed, the benchmark conditions, the before-and-after results, and whether the change was kept.
