#!/usr/bin/env python3
"""Which test files run where.

    python tools/test_split.py gate          every file the gate runs
    python tools/test_split.py gate 1 3      the second of three shards of it
    python tools/test_split.py nightly-only  the files only the nightly run reaches

The gate is every tests/test_*.py not named in tests/nightly.txt. Shards take
the sorted list in turn, so each gets fast and slow files alike."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"


def nightly_only() -> list[str]:
    names = []
    for line in (TESTS / "nightly.txt").read_text().splitlines():
        line = line.split("#")[0].split()
        if line:
            names.append(line[0])
    return names


def gate() -> list[str]:
    held = set(nightly_only())
    return sorted(p.name for p in TESTS.glob("test_*.py") if p.stem[len("test_"):] not in held)


def shard(files: list[str], i: int, n: int) -> list[str]:
    return files[i::n]


def main(argv: list[str]) -> int:
    if argv[:1] == ["nightly-only"]:
        files = [f"test_{n}.py" for n in nightly_only()]
    elif argv[:1] == ["gate"]:
        files = gate()
        if len(argv) == 3:
            files = shard(files, int(argv[1]), int(argv[2]))
    else:
        print(__doc__)
        return 2
    print(" ".join(f"tests/{f}" for f in files))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
