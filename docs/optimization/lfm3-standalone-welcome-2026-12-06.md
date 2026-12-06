# Standalone terminal welcome

The Linux welcome executable uses kernel calls and waits on terminal input
and signals. The first key stays queued while the executable restores the
terminal settings and starts `LFM3ngine-chat` in the same process. The chat
opens the GGUF when a question is submitted or a file is selected. The
standalone screen is used on x86-64 and AArch64 GCC and Clang builds with an
Xterm-compatible terminal or the Linux console. It has a compact layout.
The full editor handles completion, editing, transcript, history, and
metrics after the handoff. After `/unload`, the editor keeps the history
available. Its RSS was approximately 5.6 MiB in the unload exercise.

The editor also groups up to 64 printable keys between redraws. Control
keys end the batch and the event loop checks the inference worker between
batches. When unloading the model, the editor releases its transient
response buffer and transcript before the loader trims the heap.

## Measurements

The reference was commit `b03f119`. Both builds used GCC 13.3 Release
on Linux x86-64, a Core i7-1195G7, and affinity to four distinct cores
(`taskset -c 0-3`). The interactive runs used a 100×24 PTY with
`TERM=xterm-256color` and `LC_ALL=C.UTF-8`. The table gives medians.

| Metric | Reference | Standalone welcome |
| --- | ---: | ---: |
| `LFM3ngine` file | 43,216 B | 3,256 B |
| `LFM3ngine-chat` file | | 43,216 B |
| Engine module file | 3,477,568 B | 3,477,568 B |
| Total installed executable and module files | 3,520,784 B | 3,524,040 B |
| Welcome RSS | 2,888 KiB | 16 KiB |
| Welcome PSS | 828 KiB | 16 KiB |
| Welcome anonymous PSS | 484 KiB | 12 KiB |
| Welcome kernel page tables (`VmPTE`) | 52 KiB | 24 KiB |
| CPU during 8 s of settled welcome | 0 ms | 0 ms |
| Process CPU for editing a 1 KiB paste | 21.43 ms | 1.94 ms |
| Process CPU for editing an 8 KiB paste | 172.55 ms | 9.72 ms |
| First visible word for a short prompt, including model load | 612 ms | 615 ms |
| First visible word for a 3.4 KiB prompt, including model load | 3,957 ms | 3,878 ms |

Memory and idle CPU came from `/proc/PID/smaps_rollup`, `status`, and
`schedstat` over three pairs. Kernel page tables are accounted for
separately from RSS and PSS. The paste timings used 12 alternating pairs
per length. The PTY wrote a natural prose draft, cleared it with Ctrl+U,
and submitted `/model`. CPU time spans the paste through the path editor
confirmation. This includes the welcome handoff on the candidate and
does not open a GGUF.

For latency, another 12 alternating pairs pasted a short French question
asking for the capital of France. Timing runs from input at the welcome
through the first visible answer word. Each run used a fresh process with
LFM3 1.7B Q4_K_M already warm in the Linux page cache. The median paired
difference was +2 ms, with a range from −22 to +83 ms. A separate set of
12 pairs during development gave a median paired difference of −1.5 ms,
with a range from −16 to +16 ms. No reproducible change in latency was
resolved at this scale. The built inference module and benchmark
executable were byte-identical to the reference.

For the longer prompt, six alternating pairs pasted a 3,473-byte
maintenance note followed by the same question. The first visible word
arrived 70 to 121 ms sooner in all six pairs, with a median paired
improvement of 81 ms.

The x86-64 launcher was built with GCC and Clang, and its ELF has a single
readable and executable load segment, no interpreter, and no dynamic
relocations. The AArch64 sources were cross-compiled to objects. Runtime
measurements used x86-64.
