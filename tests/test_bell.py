"""The bead-loaded string: solved eigenfrequencies against an independent
finite-difference Sturm-Liouville solve, the harmonic 1:2:3, the bell
stretch 1:2.3049:3.5818, and the synthesised note's spectrum. Runs the
example's own solve/check pair, so the README's claims are the test."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "bell"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_string_becomes_a_bell():
    sys.path.insert(0, str(EX))
    try:
        reference = _load("reference", EX / "reference.py")  # noqa: F841
        run = _load("bell_run", EX / "run.py")
        out = run.solve()
        run.check(out)
        om_u = out[0.0][0]
        om_b = out[run.BEAD][0]
        assert np.allclose(om_u / np.pi, [1, 2, 3], atol=1e-6)
        assert abs(om_b[1] / om_b[0] - 2.3049) < 1e-3
    finally:
        sys.path.remove(str(EX))
        # the bare names must not leak: later tests import their own
        # example's 'reference' and would get bell's (module collision)
        sys.modules.pop("reference", None)
        sys.modules.pop("bell_run", None)
