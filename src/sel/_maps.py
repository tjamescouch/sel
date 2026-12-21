"""Keep a long session under the kernel's limit on memory maps.

Every compiled function is a few memory maps, and JAX keeps what it has
compiled. A sweep that solves the same selection at twenty values compiles
twenty sets, and Linux allows a process 65,530 maps by default
(vm.max_map_count): past that, the next compilation fails with "LLVM
compilation error: Cannot allocate memory" and the process aborts.

So before a top-level solve, when the process is most of the way to that
limit, drop JAX's compiled code. What is still in use compiles again on its
next call; nothing else changes. Only Linux has the limit and the /proc
files that count against it, so elsewhere this does nothing.
"""
from __future__ import annotations

import gc
import sys

FRACTION = 0.6          # of the limit: one large solve can add several thousand maps
relieved = 0            # how many times the caches were dropped, for tests and reports


def count() -> int | None:
    """Memory maps this process holds, or None where that cannot be read."""
    try:
        with open("/proc/self/maps", "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return None


def limit() -> int | None:
    try:
        with open("/proc/sys/vm/max_map_count") as f:
            return int(f.read())
    except (OSError, ValueError):
        return None


def relieve() -> bool:
    """Drop JAX's compiled code if the process is near its map limit."""
    global relieved
    if not sys.platform.startswith("linux"):
        return False
    have, most = count(), limit()
    if have is None or most is None or have <= FRACTION * most:
        return False
    import jax
    jax.clear_caches()
    gc.collect()
    relieved += 1
    return True
