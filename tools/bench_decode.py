"""Measure single-conversation decode throughput with the application's own timer."""

import argparse
from pathlib import Path
import re
import statistics
import subprocess
import sys


DEFAULT_PROMPT = (
    "Write a detailed science fiction story about an explorer visiting Mars. "
    "Develop the characters, explore the landscape, and include dialogue. "
    "Write at least 1000 words."
)
METRICS = re.compile(rb"(\d+) tokens \| ([\d.]+) tok/s \| first token ([\d.]+) s")


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--reference", type=Path, help="baseline executable for alternating runs")
    parser.add_argument("--allow-output-differences", action="store_true",
                        help="report output differences between the two binaries")
    parser.add_argument("--runs", type=positive_int, default=5, help="runs per executable")
    parser.add_argument("--tokens", type=positive_int, default=384)
    parser.add_argument("--context", type=positive_int, default=4096)
    parser.add_argument("--threads", type=positive_int, help="override the application's thread selection")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, help="use seeded sampling (default: greedy)")
    args = parser.parse_args()
    opts = ["--prompt", args.prompt, "--max-tokens", str(args.tokens), "--context", str(args.context)]
    opts += ["--greedy"] if args.seed is None else ["--seed", str(args.seed)]
    if args.model:
        opts += ["--model", str(args.model.resolve())]
    if args.threads:
        opts += ["--threads", str(args.threads)]

    if args.allow_output_differences and not args.reference:
        parser.error("--allow-output-differences requires --reference")
    binaries = [("current", args.binary.resolve())]
    if args.reference:
        binaries.insert(0, ("reference", args.reference.resolve()))
    rates = {label: [] for label, _ in binaries}
    first_times = {label: [] for label, _ in binaries}
    expected = {}
    output_matches = 0
    for run in range(args.runs):
        order = binaries if run % 2 == 0 else reversed(binaries)
        outputs = {}
        for label, binary in order:
            try:
                result = subprocess.run([binary, *opts], capture_output=True)
            except OSError as exc:
                sys.exit(str(exc))
            match = METRICS.search(result.stderr)
            if result.returncode or not match:
                sys.stderr.buffer.write(result.stderr)
                sys.exit(f"{binary} failed to produce decode metrics")
            count, speed, first = match.groups()
            if int(count) < 2:
                sys.exit("Need at least two generated tokens to measure decode throughput")
            output = (count, result.stdout)
            key = label if args.allow_output_differences else "full"
            if output != expected.setdefault(key, output):
                sys.exit(f"Generated text or token count differed at run {run + 1} ({label})")
            outputs[label] = output
            rates[label].append(float(speed))
            first_times[label].append(float(first))
            print(f"{run + 1} {label}  {int(count)} tokens  {float(speed):.2f} tok/s  "
                  f"first token {float(first):.2f} s", flush=True)
        if args.allow_output_differences:
            output_matches += outputs["current"] == outputs["reference"]
    for label, values in rates.items():
        print(f"{label} median {statistics.median(values):.2f} tok/s  "
              f"range {min(values):.2f}–{max(values):.2f}  "
              f"median first token {statistics.median(first_times[label]):.2f} s")
    if len(binaries) == 2:
        ratio = statistics.median(rates["current"]) / statistics.median(rates["reference"])
        print(f"Median change {100 * (ratio - 1):+.2f}%")
    if args.allow_output_differences:
        print(f"Identical text and token count in {output_matches}/{args.runs} pairs")


if __name__ == "__main__":
    main()
