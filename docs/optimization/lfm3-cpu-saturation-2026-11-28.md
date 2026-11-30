# CPU saturation and large pages for LFM3 weights

The large-page prototype copied model weights into private anonymous memory
at model load. The application uses a shared file mapping for the weights
and opens the engine after the first question or model selection.

## Benchmark conditions

Measurements used LFM3 1.7B Q4_K_M, a warm GGUF, llama.cpp b11960, and a native
GCC 13.3 Release build. The i7-1195G7 had four physical cores and eight logical
CPUs. It ran Linux 6.8.0-147, on AC power with the balanced profile, while the
desktop was active. Tests ran sequentially with a 4,096-token context,
seed 2026, and the normal sampler.

## Results with large pages

Three alternating pairs per prompt compared the file mapping and the
large-page prototype. Each reply was 192 tokens. All replies matched the
original `db06845` build byte for byte.

| Reply | File mapping, tok/s | Large pages, tok/s | Change |
| --- | ---: | ---: | ---: |
| Cartographer story | 26.34 (26.16–27.08) | 26.77 (26.60–27.47) | +1.63% |
| Linux page-cache explanation | 27.26 (27.15–27.30) | 27.33 (27.26–27.57) | +0.26% |
| Python LRU implementation | 27.20 (27.18–27.27) | 27.45 (27.39–27.60) | +0.92% |
| Harmonic mean of medians | 26.93 | 27.18 | +0.94% |

Values in parentheses give the range. Median time to first token after
model open stayed between 0.54 and 0.55 seconds in both modes. End-to-end
times including model open and process exit increased by 0.06–0.16 seconds
on these short runs. Peak process RSS was approximately 1,119 MiB in both
modes. With large pages enabled roughly 1 GiB of the process was backed by
private anonymous huge pages. The large-page launch mode was removed.

A single 512-token pair for the story gave 27.22 → 27.32 tok/s, with
identical output. The large-page run took 19.68 seconds end to end versus
19.57 seconds for the file mapping.

The terminal smoke test opened the model by submitting a question, streamed
a reply, stopped it, and reset the chat in both modes. At the welcome screen
both processes measured 2,940 KiB RSS and had yet to map the engine or GGUF.
During generation the enabled session had 1,064,960 KiB of anonymous huge
pages.

## CPU and kernel screening

A 144-token cartographer story compared thread counts with the original
binary. Linux chose CPU placement.

| Decode threads | tok/s |
| ---: | ---: |
| 2 | 22.96 |
| 3 | 25.06 |
| 4 | 26.26 |
| 5 | 25.68 |
| 6 | 25.37 |
| 8 | 21.19 |

The table gives medians where a configuration was repeated. A 96-token
screen measured about 380% process CPU use at four threads. Six workers with
shared-tail scheduling consumed 563% and reached 25.75 tok/s. Eight workers
with contiguous scheduling consumed 730% and reached 20.68 tok/s. The
default four-thread selection was kept.

On the same 96-token story, four-thread balanced runs measured 26.52 and
27.08 tok/s. Holding the Linux Performance profile measured 26.39, 26.84
and 27.15 tok/s. There was no consistent gain. The profile hold ended with
each benchmark and the system returned to balanced.

| Trial | Decode screening, tok/s | Decision |
| --- | --- | --- |
| Software prefetch distance and locality | 25.41–26.38 against nearby references at 26.39 and 26.84 | Keep the two-row low-locality prefetch |
| Contiguous ranges and shared-tail sizes with four workers | 26.26–26.89 against a 26.84 reference | Keep the existing schedule |
| Align activation blocks and precompute Q4_K bias sums | 26.12–26.37 against a 26.36 reference | Drop |
| Per-worker barrier slots or acquire/release barrier | 26.02–26.18 against a 26.37 reference | Drop |
| Projection block unroll factors of 2, 8 and 12 | 25.72, 26.18 and 24.20 against a 26.37 reference | Keep factor 4 |
| Hardware FP16 scale conversion | 26.31–26.32 on the story against 26.25–26.36, and 27.00–27.12 for code against a 26.99 initial reference | Drop |
| 256-bit VNNI projection variants | 25.56–26.27 against references at 26.23 and 27.12 | Keep 512-bit kernels |
| Huge-page advice on the file mapping | 27.03–27.21 on the page-cache explanation against adjacent references at 27.21–27.68 | Keep the normal file mapping for default runs |

## Benchmark prompts

- “Write a detailed science fiction story about a cartographer exploring a missing island. Develop the characters, landscape and dialogue.”
- “Explain how the Linux page cache works, with examples and a detailed discussion of the performance effects.” The benchmark used the French wording.
- “Write a Python implementation of an LRU cache using a hash map and an explicit doubly linked list. Explain the invariants and provide a usage example.”
