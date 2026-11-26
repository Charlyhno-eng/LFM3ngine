# Mini Inference

## Project goal

Run the local LiquidAI LFM3 1.7B text model (Q4_K_M GGUF) in a lightweight Linux chat for IoT hardware. The application is written in C11, provides a GTK 3 interface and a terminal mode, and calls llama.cpp through its C API.

Keep RAM usage as low as possible, especially at idle before loading a model. Preserve the lightweight X11 welcome path and defer loading GTK and the inference engine until needed.

The X11 startup reference is **2.77 MiB RSS** (median of five launches on the i7-1195G7 under KWin/X11). Samples were taken three seconds after launch, before opening the model chooser. See the [startup memory measurements](docs/optimization/README.md#x11-idle-memory-with-an-at-spi-bus).

## Current behavior

- The user can queue the first question while the model loads. Responses stream as they are generated, generation can be stopped, and the context is reused across turns.
- The interface reports tokens per second, resident memory, and process CPU usage.
- For embedded builds, `MINI_GUI=OFF` selects the terminal interface. The application takes no launch arguments. Use the separate `mini-inference-bench` target for performance experiments.
- Consult the [optimization record](docs/optimization/README.md#optimization-record) before revisiting a performance experiment.

## Local testing

- The local test model is `/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf`. Select it in GTK or pass its path with `--model` to `mini-inference-bench`.

## Documentation

- Keep the root `README.md` limited to the project title, a brief description, the launch command, and the installation commands. Put the launch command before the installation commands.
- Store all other project documentation as Markdown under `docs/`.
- Use the [documentation index](docs/README.md) to find the Linux usage and architecture guides.
- Store all performance and optimization documentation under `docs/optimization/`. Record new experiments in the [optimization record](docs/optimization/README.md#optimization-record), including what changed, the benchmark conditions, the before-and-after results, and whether the change was kept.
