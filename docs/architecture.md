# Architecture

| Location | Responsibility |
| --- | --- |
| `src/app/main.c` | Start the terminal chat or handle line-oriented input and output. |
| `src/app/engine_loader.c`, `src/app/engine_module.*` | Connect the chat to the inference engine when it first opens a model. |
| `src/app/terminal_chat.c` | Manage the transcript, editor, history, and inference worker in the interactive terminal. |
| `src/app/markdown.c` | Render CommonMark nodes into the terminal transcript. |
| `src/app/benchmark.c` | Parse benchmark flags and run one or more prompts. |
| `src/app/options.h`, `src/app/terminal_io.*` | Share chat defaults, plain streams, and resource sampling. |
| `src/engine.c`, `src/engine.h` | Load the LFM model, assemble its ChatML prompt, own the conversation state, and stream final answer tokens through a callback. |
| `src/backend/` | Implement chat sampling and optimized CPU kernels in C. |
| `cmake/Lfm3Backend.cmake` | Select LFM model implementations from the pinned llama.cpp release and patch its CPU, model and tokenizer sources at configure time. |

The terminal chat loads the adjacent engine module when it opens a model.
The module and benchmark use the same C11 `mini-engine` target.
All application and backend source files under `src/` are C. Building
llama.cpp and the generated adaptations of its sources requires C++.
The interactive terminal starts its worker on demand.
The worker owns the engine and serializes loading, generation, reset, and
shutdown. It closes the current model before opening another. The terminal
loop draws the transcript and handles input while the worker runs. The
interface uses an atomic cancellation flag to stop a response. When input
or output is redirected, the chat reads and processes questions synchronously.

The engine decodes each question into the conversation sequence, including
LFM3's empty reasoning block, then shares that prefix with a temporary
sequence for generation. When the reply contains only visible tokens, the
engine keeps its decoded attention and convolution state for the next turn.
If the reply contains hidden reasoning, the engine keeps the state from
before generation and replays the visible tokens with the next question.
When the turn needs more room or the caller requests a reset, the engine
clears the context.

Build directories and local GGUF models are ignored by Git.
