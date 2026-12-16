"""Probe French chat with an English technical term on LFM3 1.7B Q4_K_M."""

import argparse
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("bench", type=Path)
    args = parser.parse_args()
    # Check common words in the prose, not the technical term or the heading.
    french = set("le la les des du une est et pour dans avec qui que sur par".split())
    english = set("the of is and for in with that which are from to by".split())
    for seed in (412, 42, 2026):
        reply = subprocess.check_output(
            [args.bench.resolve(), "--model", args.model, "-c", "32768", "-t", "4",
             "-s", str(seed), "-n", "192", "-p", "Que penses-tu du biocomputing?"],
            encoding="utf-8")
        words = set(re.findall(r"[^\W\d_]+", reply.casefold()))
        if len(words & french) < 3 or len(words & french) <= len(words & english):
            raise SystemExit(f"Expected French prose for seed {seed}\n{reply}")
        print(f"Seed {seed} passed")


if __name__ == "__main__":
    main()
