"""The elastica example's claims, pinned: below the critical load the
straight rod is certified; above it a cold start escapes the constrained
saddle and lands on the exact elliptic solution."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "elastica"
_spec = importlib.util.spec_from_file_location("elastica_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

SRC = (EX / "elastica.sel").read_text()


def test_below_the_critical_load_the_straight_rod_is_the_minimum():
    w = sel.Program(SRC).edit(lam="lam = 4.0").run("elastica")
    assert w.converged
    assert abs(float(w.objective) - 4.0) < 1e-6


def test_above_it_a_cold_start_lands_on_the_exact_buckled_branch():
    w = sel.Program(SRC).run("elastica")          # lam = 10.5 as pasted
    assert w.converged
    assert float(w.objective) < 10.5 - 1e-2
    th = w["th"]
    ss = np.linspace(0.0, 1.0, 200)
    ths = np.array([float(th(s)) for s in ss])
    if ths[0] < 0:
        ths = -ths                                 # the pitchfork's two arms
    gap = float(np.max(np.abs(ths - reference.buckled_exact(10.5, ss))))
    assert gap < 1e-6
