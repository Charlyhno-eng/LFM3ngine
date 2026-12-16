# Linux usage

Building requires CMake 3.22 or later and C and C++ compilers. The default
interactive interface also needs the wide-character ncurses development
library. You can build offline once these tools are installed. CMake
verifies and extracts the bundled llama.cpp core source archive, including
its licenses, from `third_party/`. The archive contains the shared llama.cpp
loader and tokenizer, the LFM3 model implementation, and the GGML CPU backend.
Build and launch commands are in the
[root README](../README.md).

Inference runs locally. The engine reads a GGUF already present on the
machine and uses llama.cpp as a native library. Copy the model to the
machine and open it with `/model /path/to/model.gguf`.

## Terminal chat

Run `./build/LFM3ngine` in a terminal using a UTF-8 locale. Type a
question to load the default model and queue that question automatically.
Use `/model` to edit the current GGUF path, or the default path before a
model has been selected. Press Enter to load the path in the input field.
If the file is missing or unreadable, the path stays in the input field so
you can correct it and press Enter again.

| Input | Action |
| --- | --- |
| `/model` | Fill the input with the GGUF path so you can edit it. Use Backspace or Delete to remove characters, or Ctrl+U to clear the input. |
| `/model /path/to/model.gguf` | Load a file, remember its absolute path after a successful load, and start a fresh conversation. Paths with spaces can be entered directly. |
| `/new` | Clear the transcript and start a fresh conversation with the current model. |
| `/status` | Show or hide details for the loaded model, including context usage, inference threads, and attention cache format. Details update when the current operation finishes. |
| `/unload` | Release the model and clear the conversation when idle. The next question loads the default model, or use `/model <path>` to select one. |
| Tab | Complete a unique slash-command suggestion shown above the input. |
| Up and Down | Recall submitted prompts and return to the current draft. |
| Page Up and Page Down | Scroll through the transcript. |
| `/help` | Open or close the shortcut list and show the GGUF path for the loaded, loading, or default model. |
| Ctrl+C, `/quit`, or Ctrl+D on an empty prompt | Exit. |

While the model is loading or answering, press Enter to queue one question.
If a model fails to load, use `/model` with another file. The queued question
is sent after the next successful load. Model switching is available when
the current operation finishes.

The chat asks the model to answer simple questions briefly and develop complex
answers in Markdown. You can request a specific length in your question.
The transcript shows responses as they stream, with their Markdown syntax
visible. A horizontal rule separates the scrolling transcript from the fixed
header. The header reports the active file, resident memory, process CPU
usage, decode throughput, time to first token and context occupancy. `Ctx`
shows the number of tokens in use out of the available capacity and updates
as the reply streams.
The throughput averages the token intervals from the first generated token to
the latest one, including at the end of the response.
On a multicore machine, 100% CPU corresponds to one fully occupied core.

The chat saves the selected path in `$XDG_CONFIG_HOME/LFM3ngine/model-path`
or `~/.config/LFM3ngine/model-path`. On later launches, the first question
opens the saved model. The chat also reads paths saved before the rename
until you select a model in LFM3ngine. Set `MINI_MODEL` to override the
saved choice at launch.

```sh
MINI_MODEL="/path/to/model.gguf" ./build/LFM3ngine
```

The chat accepts LiquidAI LFM3 text GGUFs with a compatible chat template.

On x86-64 and AArch64 Linux with GCC or Clang, the interactive build uses
a small standalone welcome screen on Xterm-compatible terminals and the
Linux console. The first key opens the full editor and goes through its
normal input handling. The engine is loaded when you submit a question or
select a GGUF. After `/unload`, the editor keeps the input history available.

When moving the build, keep `LFM3ngine`, `LFM3ngine-engine.so`, and
`LFM3ngine-chat` (when present) in the same directory. The `LFM3ngine`
target builds all the files it needs.

## Pipes and redirected input

With input or output redirected, the program reads one question per line.
Responses go to standard output as plain Markdown. Timing, RAM, CPU, and
errors go to standard error. You can put `/help`, `/model`, `/new`, `/status`,
`/unload`, and `/quit` on their own lines. Help (including the GGUF path), status, and unload messages also
go to standard error. Ctrl+C cancels the current operation and exits. If a default
file is unavailable, the first input can
also be a bare GGUF path.
In line mode, `/model` without a path loads the default model.

```sh
printf '%s\n' 'What is a page cache?' 'Give a Linux example.' | ./build/LFM3ngine
```

On a machine used for scripts or line-by-line chat, build with ncurses
disabled. This build uses the same input and output protocol in a terminal
or over a pipe. Install only `build-essential` and `cmake` on Debian.

```sh
cmake -S . -B build-minimal -DMINI_TERMINAL_UI=OFF
cmake --build build-minimal --target LFM3ngine --parallel 4
printf '%s\n' 'What is a page cache?' |
    MINI_MODEL="/path/to/model.gguf" ./build-minimal/LFM3ngine
```

## Response length

LFM3 starts with a hidden reasoning block when space permits. The model
can close it early. The engine allows up to 96 reasoning tokens and at most
half the available reply budget. Hidden tokens count toward the 1,024-token
limit and generation metrics. The first visible word can therefore arrive
later than the reported first token. The conversation uses a 32,000-token
context by default.

Set `MINI_CONTEXT` to an integer between 128 and 32,768 to change the
conversation budget. For example, run
`MINI_CONTEXT=16384 ./build/LFM3ngine`. With LFM3 1.7B Q4_K_M, an AVX-512F,
AVX-512BW and F16C CPU build, and four inference threads, budgets of
8,192 tokens and above select the Q8_0 attention cache for the whole
conversation. Short requests in that mode also use Q8_0. Context budgets
below 8,192 tokens use F16. [CPU benchmark results](optimization/lfm3-attention-cache-2026-11-27.md)

The terminal shows a warning when a completed reply leaves at most one
eighth of the context free. A sufficiently large next question can also
trigger a reset directly. A **Context reset** marker in the transcript
identifies where the model lost access to the preceding conversation.
Earlier turns remain available in the terminal scrollback.

If CMake reports that the project has moved, configure a fresh build
directory with `-B`. The cache stores absolute paths.

## Automatic generation acceleration

LFM3ngine automatically uses an approximate vocabulary shortlist
with a GCC x86-64 build supporting AVX-512BW, AVX-512VL and VNNI, one to four CPU
threads and a compatible LFM3 1.7B Q4_K_M GGUF. The engine creates a
64.5 MiB vocabulary projection on first use. It calculates original Q6_K
scores for up to 2,048 shortlisted tokens and any end-of-generation tokens.
The shortlist can omit tokens and change replies. The engine uses the full vocabulary
when the acceleration is unavailable.
[CPU benchmark results](optimization/lfm3-vocabulary-threads-2026-12-05.md)

## Benchmark

Use the separate benchmark with LFM3 1.7B Q4_K_M and an ordinary prompt.

```sh
cmake --build build --target LFM3ngine-bench --parallel 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
./build/LFM3ngine-bench --model "$model" --threads 4 --context 4096 \
  --seed 2026 --max-tokens 128 --prompt "Explain how the Linux page cache works."
```

Pass `--prompt` multiple times to reuse the context across turns. To compare
builds, save the baseline executable and run both binaries with identical
arguments, alternating which one runs first. Compare the median decode rates
and use `cmp` on the captured standard output to check for identical replies.

## CPU decode with mixed precision

The standard launch uses mixed precision automatically for LFM3 1.7B
Q4_K_M with four workers on native AVX-512BW/VL/VNNI and GFNI builds.
The first prompt calibrates a three-bit copy of selected matrices in RAM.
Each compressed row also stores a correction for its average rounding error.
The GGUF stays unchanged. Allow about 517 MiB extra and a longer wait for
the first token after loading or starting a new conversation. Later turns
reuse the copy. Responses can differ from the original weights. Other
worker counts and unsupported builds keep the original projections.
[Measurements and quality checks](optimization/lfm3-correction-2026-12-12.md)

### Optional disk cache for a shared first batch

On Linux, if several sessions start with the same long document or the
same opening question, the four-worker Q3 path can reuse its calibration.
This saves time before the first token. It uses about 518 MiB on disk
and requires `libcrypto.so.3` at runtime. To opt in, use a dedicated
private directory on a trusted local filesystem.

```sh
mkdir -p -m 700 "$HOME/.cache/lfm3ngine-q3"
MINI_Q3_CACHE="$HOME/.cache/lfm3ngine-q3" ./build/LFM3ngine
```

The first use builds and saves the cache. Treat its contents as private
because the fitted weights and corrections depend on the prompt. The
files remain after `/new` and `/unload`. Keep a separate directory for
each calibration. To stop using the cache, omit the variable. Remove
the dedicated directory when you no longer need the data.

The directory must be an absolute path owned by the current user with
no access for group or others. Files are created once. An unavailable
cache, changed input statistics, different weights or damaged data
trigger normal computation for the affected rows. To refresh existing
files, start with an empty directory.

A cache hit maps the verified files read-only. This lets Linux reclaim
their pages under memory pressure. Leave the files unchanged until all
sessions using them have unloaded the model. Truncating a mapped file
can crash a running session. [Measurements](optimization/lfm3-five-2026-12-14.md)
