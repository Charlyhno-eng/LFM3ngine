# Mini Inference

## Project goal

Run the local Ternary Bonsai 2 2B model (PQ2_0 GGUF) in a lightweight Linux chat for IoT hardware. The application is written in C11, provides a GTK 3 interface and a terminal mode, and calls the C/C++ inference engine through its C API.

## Current behavior

- The user can queue the first question while the model loads. Responses stream as they are generated, generation can be stopped, and the context is reused across turns.
- The interface reports tokens per second, resident memory, and process CPU usage.
- The x86-64 build defaults to the Bonsai-optimized ik_llama.cpp backend. For embedded builds, `MINI_GUI=OFF` selects the terminal interface. The application takes no launch arguments. Use the separate `mini-inference-bench` target for performance experiments.
- Consult the [optimization record](docs/optimization/README.md#optimization-record) before revisiting a performance experiment. The earlier project notes reported a median increase from 21.5 to 45.1 tokens/s on the i7-1195G7. The comparison protocol for that result was unavailable when the later tests were documented.

## Local testing

- The local GGUF test files are in `/home/charly/Documents/Autres/IA-models/`. Select a file from that directory in GTK or pass its path with `--model` to `mini-inference-bench`.

## Documentation

- Keep the root `README.md` limited to the project title, a brief description, the launch command, and the installation commands. Put the launch command before the installation commands.
- Store all other project documentation as Markdown under `docs/`.
- Use the [documentation index](docs/README.md) to find the Linux usage and architecture guides.
- Store all performance and optimization documentation under `docs/optimization/`. Record new experiments in the [optimization record](docs/optimization/README.md#optimization-record), including what changed, the benchmark conditions, the before-and-after results, and whether the change was kept.
