"""Shared test configuration.

JAX caches every compiled executable for the life of the process, so a full
suite run accumulates the XLA programs of every test. Dropping the caches
after each test module keeps one process's footprint near the largest single
module instead of the sum of all of them (tests never share compiled
functions across modules, so nothing is recompiled)."""
import pytest


@pytest.fixture(autouse=True, scope="module")
def _clear_jax_caches_per_module():
    yield
    try:
        import jax
        jax.clear_caches()
    except Exception:
        pass
