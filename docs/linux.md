# Linux usage

Building requires CMake 3.22 or later, C and C++ compilers, and network
access on the first configuration to fetch the selected backend. GTK builds
also require pkg-config and the GTK 3 development headers. The model
download and installation commands are in the [root README](../README.md).

## GTK chat

Use the launch command in the [root README](../README.md). You can submit a
question while the model loads or queue the next question during generation.
Use Stop to end the current response and New chat to start a fresh conversation.
Up and Down in the input field navigate submitted prompts and restore the draft.

## Response length

The chat asks the model to develop explanations and respect the requested
length. The default limit is 1,024 generated tokens per reply. Generation can
end earlier when the model finishes the answer. The conversation has a
4,096-token context.

## Terminal build

To build a terminal-only version with the Prism backend, run these commands.

```sh
cmake -S . -B build-cli-verified -DMINI_GUI=OFF -DMINI_IK=OFF
cmake --build build-cli-verified --target mini-inference --parallel 4
./build-cli-verified/mini-inference
```

The terminal build reads one question per line and keeps the conversation
across questions. Press Ctrl+D to exit.

If CMake reports that the project has moved, configure a fresh build
directory with `-B`. The cache stores absolute paths.

## GTK accessibility bus warning

If GTK reports a missing `at-spi/bus_0` socket in a systemd desktop session
with AT-SPI, restart the user service and relaunch the chat.

```sh
systemctl --user restart at-spi-dbus-bus.service
gdbus call --session --dest org.a11y.Bus --object-path /org/a11y/bus --method org.a11y.Bus.GetAddress
```
