# Architecture

| Location | Responsibility |
| --- | --- |
| `src/app/welcome.c`, `src/app/linux_start.S`, `src/app/welcome.ld` | Start a standalone Linux welcome screen and pass control to the chat when the terminal has input. |
| `src/app/main.c` | Start the terminal chat or handle line-oriented input and output. |
| `src/app/engine_loader.c`, `src/app/engine_module.*` | Connect the chat to the inference engine when it first opens a model. |
| `src/app/model_preference.*` | Read and save the local GGUF path selected with `/model`. |
| `src/app/terminal_chat.c` | Manage the transcript, editor, history, and inference worker in the interactive terminal. |
| `src/app/benchmark.c` | Parse benchmark flags and run one or more prompts. |
| `src/app/options.h`, `src/app/terminal_io.*` | Share chat defaults, plain streams, and resource sampling. |
| `src/engine.c`, `src/engine.h` | Load the LFM model, assemble its ChatML prompt, own the conversation state, and stream final answer tokens through a callback. |
| `src/backend/` | Implement chat sampling and optimized CPU kernels in C. |
| `cmake/Lfm3Backend.cmake` | Restrict the model loader to LFM3 and patch the bundled CPU and tokenizer sources at configure time. |

On supported Linux builds, the welcome executable uses kernel calls and
blocks waiting for terminal input or a signal. It restores the terminal
settings and uses `execve` to run the adjacent chat executable in the same
process. The first key stays in the terminal input queue. Redirected streams
and other terminal types go directly to the chat executable. The terminal
chat loads the adjacent engine module when it opens a model.
The module and benchmark use the same C11 `mini-engine` target. Clients can use
that target or load the module through the [native C API](native-api.md).
The application sources are C11. Building the bundled llama.cpp dependency
requires C++. A C ABI accessor in the adapted dependency exposes its graph
scheduler so the C engine can discard unused scratch pages.
The bundled source archive contains the LFM3 model implementation and the
GGML CPU backend, including its architecture-specific kernels. The linked
module uses the built-in CPU device.
The ncurses interface starts its worker on demand and displays the model's
Markdown as plain text. A build with `MINI_TERMINAL_UI=OFF` uses the
line-oriented interface for all input and removes the ncurses dependency.
The worker owns the engine and serializes loading, generation, reset, and
shutdown. It closes the current model before opening another. The terminal
loop indexes wrapped lines by offsets into the turn text and draws the
visible part of the transcript while the worker runs. Streaming adds to
that index from the last processed byte. The interface uses an atomic
cancellation flag to stop a response. When input or output is redirected,
the chat reads and processes questions synchronously.

The engine decodes each question into the conversation sequence, including
LFM3's empty reasoning block, then shares that prefix with a temporary
sequence for generation. When the reply contains only visible tokens, the
engine keeps its decoded attention and convolution state for the next turn.
If the reply contains hidden reasoning, the engine keeps the state from
before generation and replays the visible tokens with the next question.
When the turn needs more room or the caller requests a reset, the engine
clears the context. The terminal marks automatic resets in the transcript.

Git ignores build directories, GGUF files and the local model preference.
