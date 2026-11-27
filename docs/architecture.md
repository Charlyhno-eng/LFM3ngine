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
| `src/engine.c`, `src/engine.h` | Load the LFM model, assemble its ChatML prompt, own the conversation state, and stream final answer tokens through a callback. |
| `cmake/Lfm3Backend.cmake` | Select LFM model implementations from the pinned llama.cpp release and tune CPU scheduling and Q8 attention. |
| `cmake/X11Musl.cmake` | Build the optional musl launcher. |
| `tools/bench_decode.py` | Alternate benchmark executables and compare their metrics and outputs. |

The GTK module, terminal chat and benchmark use the same C11 `mini-engine`
target. With `MINI_GUI=ON` and X11 support available at build time,
`mini-inference` draws its welcome window with XCB. The default model
opens the adjacent `mini-inference-gtk` directly. When a picker is needed,
it runs in a child process and returns the selected path over a pipe.
The launcher replaces itself with the GTK chat under the same PID. On a
Wayland session or when the GTK welcome is requested, it starts GTK
directly. When X11 advertises an AT-SPI bus, a short-lived companion
process checks whether accessibility is active before the launcher chooses
the welcome screen. The GTK executable opens the adjacent engine module on demand.
The terminal chat and benchmark link the engine directly.
With `MINI_GUI=OFF`, the chat reads one question per line. Both interfaces
use the same pinned llama.cpp release for LFM text models.

Keep the engine API independent of GTK. A single caller owns an engine
instance and serializes generation, reset and shutdown. The GTK worker is
that caller in the graphical chat. The first accepted file path creates the
chat widgets and starts the worker, which loads the engine module on that
thread. The worker closes the previous engine before opening another model
and posts output to the main loop, which accumulates and renders the active
reply as Markdown. The atomic cancellation flag lets the interface request
a stop during generation.

The engine decodes each question into the conversation sequence, including
LFM3's empty reasoning block, then shares that prefix with a temporary
sequence for generation. When the reply contains only visible tokens, the
engine keeps its decoded attention and convolution state for the next turn.
If the reply contains hidden reasoning, the engine keeps the state from
before generation and replays the visible tokens with the next question.
When the turn needs more room or the caller requests a reset, the engine
clears the context.

Build directories and local GGUF models are ignored by Git.
