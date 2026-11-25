# Architecture

| Location | Responsibility |
| --- | --- |
| `src/app/welcome_x11.c` | Draw the X11 welcome screen, start the model picker and transfer the process to GTK. |
| `src/app/gtk_main.c` | Start the GTK chat or handle an initial file-picker request. |
| `src/app/main.c` | Drive the line-oriented terminal chat. |
| `src/app/gui.c` | GTK widgets, prompt history, and coordination between the main loop and the engine worker. |
| `src/app/markdown.c` | Render CommonMark nodes into the GTK transcript using text tags. |
| `src/app/engine_loader.c`, `src/app/engine_module.*` | Load the GTK build's engine module and provide access to its C API. |
| `src/app/benchmark.c` | Parse benchmark flags and run a single prompt. |
| `src/app/options.h`, `src/app/terminal_io.*` | Shared chat defaults, terminal streaming and metrics formatting. |
| `src/engine.c`, `src/engine.h` | Load the model, assemble the ChatML prompt, own the conversation state, sample tokens, and stream results through a callback. |
| `src/ik/` | IK CPU kernels and private integration headers. |
| `cmake/` | Adapt the pinned IK sources and build the optional musl launcher. |
| `tools/bench_decode.py` | Alternate benchmark executables and compare their metrics and outputs. |

The GTK module, terminal chat and benchmark use the same C11 `mini-engine`
target. With `MINI_GUI=ON` and X11 support available at build time,
`mini-inference` draws its welcome window with XCB. It runs the adjacent
`mini-inference-gtk` in a child process for the first file selection.
The picker returns the selected path over a pipe. On acceptance the
launcher replaces itself with the GTK chat under the same PID. On a
Wayland session or when the GTK welcome is requested, it starts GTK
directly. When X11 advertises an AT-SPI bus, a short-lived companion
process checks whether accessibility is active before the launcher chooses
the welcome screen. The GTK executable opens the adjacent engine module on demand.
The terminal chat and benchmark link the engine directly.
With `MINI_GUI=OFF`, the chat reads one question per line. `MINI_IK` selects
the backend independently of the interface. CMake fetches a pinned revision
of either ik_llama.cpp or Prism llama.cpp. The IK integration writes adapted
copies to the build directory
and compiles them in place of the upstream translation units. Its CMake
substitutions fail at configuration time if their source patterns disappear.

Keep the engine API independent of GTK. A single caller owns an engine
instance and serializes generation, reset and shutdown. The GTK worker is
that caller in the graphical chat. The first accepted file path creates the
chat widgets and starts the worker, which loads the engine module on that
thread. The worker closes the previous engine before opening another model
and posts output to the main loop, which accumulates and renders the active
reply as Markdown. The atomic cancellation flag lets the interface request
a stop during generation.

The engine tracks the decoded position and can defer the last sampled token
until the next decode. When a new turn fits, the engine reuses the committed
attention and recurrent state. It clears that context when the new turn
needs more room or when the caller requests a reset. The IK verification
path may evaluate tentative tokens in a batch, then restore and replay the
accepted inputs if the proposal diverges.

Build directories and local GGUF models are ignored by Git. See the
[optimization record](optimization/README.md#optimization-record) before
changing backend kernels, numerical order, or scheduling.
