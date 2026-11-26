# Mini Inference

## Project goal

Run the local LiquidAI LFM3 1.7B text model (Q4_K_M GGUF) in a lightweight Linux chat for IoT hardware. The application is written in C11, provides a GTK 3 interface and a terminal mode, and calls llama.cpp through its C API.

Keep RAM usage as low as possible, especially at idle before loading a model. Preserve the lightweight X11 welcome path and defer loading GTK and the inference engine until needed.

The X11 startup reference is **2.77 MiB RSS** (median of five launches on the i7-1195G7 under KWin/X11). Samples were taken three seconds after launch on the welcome screen.

## Current behavior

- The user can queue the first question while the model loads. Responses stream as they are generated, generation can be stopped, and the context is reused across turns.
- The interface reports tokens per second, resident memory, and process CPU usage.
- For embedded builds, `MINI_GUI=OFF` selects the terminal interface. The application takes no launch arguments. Use the separate `mini-inference-bench` target for performance experiments.
- Run model performance experiments only with LFM3 1.7B Q4_K_M.
- Optimize single-conversation decode throughput in tokens per second on natural responses. Use ordinary prompts such as explanations, prose, and code. Exclude forced repetition workloads and optimizations whose benefit depends on repeated phrases.

## Local testing

- The default local model is `/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf`. GTK can switch files with **Change model…**, and `MINI_MODEL` overrides the default. Pass the test model explicitly with `--model` to `mini-inference-bench`.

## Documentation

- Keep the root `README.md` limited to the project title, a brief description, the launch command, and the installation commands. Put the launch command before the installation commands.
- Store all other project documentation as Markdown under `docs/`.
- Use the [documentation index](docs/README.md) to find the Linux usage and architecture guides.
- Store all performance and optimization documentation under `docs/optimization/`. Record what changed, the benchmark conditions, the before-and-after results, and whether the change was kept.
