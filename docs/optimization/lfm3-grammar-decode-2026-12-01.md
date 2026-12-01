# Native GBNF decoding on CPU

The engine now checks the output projection shortlist against a per-request GBNF
grammar. On a miss, the projection scores the permitted rows using the same
activation. It uses the contiguous full projection when more than one eighth of
the vocabulary is permitted. The per-request `full_logits` mode always runs the
full projection. The shortlist and both recovery paths are kept in the engine.

## Throughput

The test ran a Release build with GCC 13.3 on an Intel Core i7-1195G7 with
`LFM3-1.7B-Q4_K_M.gguf`, four threads pinned to CPUs 0–3, a 4,096-token context
and a 192-token reply cap. Each run opened a fresh engine. All modes used
greedy selection and the same prose prompt. The grammar enforces a JSON object
with a single explanation string and permits JSON whitespace between fields.
The benchmark measures token intervals after the first token. The 192-token cap
limits the measurement to a reply prefix.

| Mode | Run 1 (tok/s) | Run 2 (tok/s) | Run 3 (tok/s) | Median (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Without grammar | 29.11 | 29.12 | 29.70 | 29.12 |
| GBNF with fast projection | 29.32 | 29.61 | 29.96 | 29.61 |
| GBNF with full logits | 25.89 | 25.63 | 26.67 | 25.89 |

All nine runs emitted the same 192-token prefix byte for byte. The fast mode's
throughput overlapped the unconstrained range. Full logits had an
11.1% lower median than the unconstrained run. The old and current benchmarks
also returned identical bytes for the unconstrained prompt.

## Reproduce the throughput

Run from the repository root in Bash.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target LFM3ngine-bench -j 4
model=/path/to/LFM3-1.7B-Q4_K_M.gguf
prompt='Write a detailed explanation of why cities plant trees. Cover shade, stormwater, air quality, species selection, and long-term maintenance. Put the full explanation in a single JSON object with one string field named "explanation". Begin with { and do not use Markdown fences. Write at least 250 words.'
grammar='root ::= "{" ws "\"explanation\"" ws ":" ws "\"" [^"\\\x00-\x1f]+ "\"" ws "}" ws
ws ::= [ \t\n\r]*'
out=$(mktemp -d)

run() {
    local trial=$1 mode=$2
    shift 2
    taskset -c 0-3 ./build/LFM3ngine-bench --model "$model" --threads 4 --context 4096 \
        --max-tokens 192 --greedy --prompt "$prompt" "$@" \
        > "$out/$trial-$mode.txt" 2> "$out/$trial-$mode.stats"
    printf '%s %s ' "$trial" "$mode"
    cat "$out/$trial-$mode.stats"
}

for trial in 1 2 3; do
    if [ "$trial" -eq 2 ]; then
        run "$trial" full --grammar "$grammar" --full-logits
        run "$trial" fast --grammar "$grammar"
        run "$trial" plain
    else
        run "$trial" plain
        run "$trial" fast --grammar "$grammar"
        run "$trial" full --grammar "$grammar" --full-logits
    fi
done
```

## Verify recovery on a shortlist miss

This GBNF rule forces a rare Unicode prefix while the prompt asks for ordinary
prose. Run this with the Release benchmark on x86-64 where the fast projection
is active. The GDB commands read the shortlist check's Boolean result and the
number of allowed rows using the Linux x86-64 calling convention.

```bash
taskset -c 0-3 gdb -q -batch \
    -ex 'break check_grammar_shortlist' -ex run \
    -ex 'set $allowed = $rcx' -ex finish \
    -ex 'printf "shortlist valid=%d allowed rows=%zu\n", (int)$al, *(size_t *)$allowed' \
    -ex 'disable 1' -ex continue \
    --args ./build/LFM3ngine-bench --model "$model" -t 4 -c 4096 -n 16 -g \
    -p 'Explain why cities plant trees.' --grammar 'root ::= "𝕏🚲"'
```

The first shortlist check returned `shortlist valid=0 allowed rows=2` inside
`mini_compute_fast_output`. The engine recovered in that projection and emitted
`𝕏🚲` in six tokens. Full-logits mode and the one-thread backend emitted the
same text. The [native C example](../native-api.md) exercises a completed JSON
reply and a subsequent unconstrained request on the same loaded model.
