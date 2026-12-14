"""Exercise the optional four-worker Linux cache with LFM3 1.7B Q4_K_M."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("bench", type=Path)
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("MINI_Q3_CACHE", None)

    def answer(prompt):
        result = subprocess.run(
            [args.bench.resolve(), "--model", args.model, "-c", "32768", "-t", "4",
             "-s", "412", "-n", "96", "-p", prompt],
            check=True, stdout=subprocess.PIPE, env=env)
        assert result.stdout.strip()
        return result.stdout

    first = "Explique pourquoi certaines villes sont plus chaudes que la campagne en été."
    other = "Write a C function to merge two sorted lists and explain memory ownership."
    expected = answer(first)
    changed = answer(other)
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        env["MINI_Q3_CACHE"] = path
        root.chmod(0o755)
        assert answer(first) == expected and not list(root.iterdir())
        root.chmod(0o700)
        assert answer(first) == expected
        files = sorted(root.glob("lfm3-q3-*"))
        assert len(files) >= 4, "Requires Linux, the Q3 path and libcrypto.so.3"
        assert all((f.stat().st_mode & 0o077) == 0 for f in files)
        assert answer(first) == expected
        assert answer(other) == changed
        with files[0].open("r+b") as f:
            f.seek(512)
            corrupt = f.read(1)[0] ^ 1
            f.seek(512)
            f.write(bytes([corrupt]))
        with files[1].open("r+b") as f:
            f.truncate(242)
        files[2].unlink()
        files[2].symlink_to(files[3])
        assert answer(first) == expected
        assert files[2].is_symlink()


if __name__ == "__main__":
    main()
