# Linux usage

Building requires CMake 3.22 or later, C and C++ compilers, and network
access on the first configuration to fetch the selected backend. GTK builds
also fetch cmark and require pkg-config and the GTK 3 development headers.
Build commands are in the [root README](../README.md).

## Graphical chat

Use the launch command in the [root README](../README.md). Click **Open
default model** to load the local LFM3 file directly when it is available.
Set `MINI_MODEL` to select a different file at launch. If the local file
is missing, the welcome screen offers **Choose a GGUF model…**.
On X11 the welcome screen opens before GTK. When a file chooser is needed,
it runs in a short-lived process, so canceling returns to the welcome screen.
Wayland, active accessibility settings, and explicit `GTK_USE_PORTAL=1`
use the GTK welcome screen.
On X11 the launcher checks accessibility status if the display advertises
an AT-SPI bus. Set `MINI_GTK_WELCOME=1` to request the GTK welcome screen.

The default path is
`/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf`.
The chat accepts Liquid AI text GGUFs with a compatible chat template for
LFM3, LFM2 and LFM2.5, including the LFM2 MoE architecture. The active
filename appears above the conversation.
The chat formats Markdown in assistant replies as they arrive, including
headings, bold, italics, lists, block quotes, and code.

You can submit a question while the model loads or queue the next question during
generation. Use **Stop** to end the current response and **New chat** to start a
fresh conversation. To switch files, use **Change model…** once the chat is idle.
Selecting a model starts a fresh conversation and releases the previous model
before loading the new one. If a file fails to load, the welcome screen shows
the error and lets you choose another file.

Up and Down in the input field navigate submitted prompts and restore the draft.

When copying the graphical build, keep `mini-inference-engine.so` and the
companion `mini-inference-gtk`, if generated, beside `mini-inference`.
The `mini-inference` build target generates the required files.

### Lower-memory X11 welcome screen

On a native Linux build with GTK and X11, `MINI_X11_MUSL=ON` links the
welcome screen statically with musl and XCB. The first build downloads
the pinned X.Org sources. On Debian or Ubuntu, install `musl-tools` and `python3` in
addition to the usual build dependencies.

```sh
cmake -S . -B build-x11-musl -DMINI_X11_MUSL=ON
cmake --build build-x11-musl --target mini-inference --parallel 4
./build-x11-musl/mini-inference
```

## Response length

LFM3 uses its direct-answer chat template. The transcript displays the answer
as it streams. If the model opens a reasoning block, the app hides it and
counts its sampled tokens toward the 1,024-token reply limit and generation
metrics. The conversation uses a 4,096-token context by default.

Set `MINI_CONTEXT` to an integer between 128 and 32,768 to change the
conversation budget at launch. For example, launch the GTK build with
`MINI_CONTEXT=8192 ./build-gtk-verified/mini-inference`. The terminal
build reads the same setting. With LFM3 1.7B Q4_K_M, an AVX-512F,
AVX-512BW and F16C CPU build, and four inference threads, budgets of
8,192 tokens and above select the Q8_0 attention cache for the whole
conversation. Short requests in that mode also use Q8_0. The
4,096-token default uses F16. [CPU benchmark results](optimization/lfm3-cache-attention-fr-en-2026-11-27.md)

## Terminal build

To build a terminal-only version, run these commands.

```sh
cmake -S . -B build-cli-verified -DMINI_GUI=OFF
cmake --build build-cli-verified --target mini-inference --parallel 4
./build-cli-verified/mini-inference
```

The terminal loads the same default file when available. Set `MINI_MODEL`
to override it. If the local file is missing, the terminal asks for a GGUF
path. It then reads one question per line and keeps the conversation across
questions. Press Ctrl+D to exit.

```sh
MINI_MODEL="/path/to/model.gguf" ./build-cli-verified/mini-inference
```

If CMake reports that the project has moved, configure a fresh build
directory with `-B`. The cache stores absolute paths.

## GTK accessibility bus warning

If GTK reports a missing `at-spi/bus_0` socket in a systemd desktop session
with AT-SPI, restart the user service and relaunch the chat.

```sh
systemctl --user restart at-spi-dbus-bus.service
gdbus call --session --dest org.a11y.Bus --object-path /org/a11y/bus --method org.a11y.Bus.GetAddress
```

For headless GTK tests, start the test display first. Export its `DISPLAY`
and a private, owner-only `XDG_RUNTIME_DIR` before starting `dbus-run-session`
so that the AT-SPI service uses the test display and creates its socket in
the private directory.
