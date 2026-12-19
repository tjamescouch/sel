"""Shared test configuration.

JAX caches every compiled executable for the life of the process, so a full
suite run accumulates the XLA programs of every test. Dropping the caches
after each test module keeps one process's footprint near the largest single
module instead of the sum of all of them (tests never share compiled
functions across modules, so nothing is recompiled)."""
import os
import pathlib

import pytest

# pyproject's `pythonpath` puts this checkout first for the tests themselves;
# the interpreters they start need telling too.
_SRC = str(pathlib.Path(__file__).resolve().parents[1] / "src")
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in (_SRC, os.environ.get("PYTHONPATH")) if p)


@pytest.fixture(autouse=True, scope="module")
def _clear_jax_caches_per_module():
    yield
    try:
        import jax
        jax.clear_caches()
    except Exception:
        pass
