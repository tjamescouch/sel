"""The Allen-Cahn example's claims, pinned: the frustrated bridge is
certified cold, the conjugate program agrees exactly, and the bare
well's u = 0 saddle is refused by name."""
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "allencahn"
SRC = (EX / "allencahn.sel").read_text()


def test_the_bridge_and_its_conjugate_twin_agree_exactly():
    w = sel.Program(SRC).run("ac")
    assert w.converged
    assert "positive definite" in (w.note or "")
    wm = sel.Program(SRC.replace("(x^2 - y^2)", "(y^2 - x^2)")).run("ac")
    assert abs(float(w.objective) - float(wm.objective)) < 1e-12
    g = np.linspace(-1.0, 1.0, 81)
    GX, GY = np.meshgrid(g, g)
    U = np.asarray(w.fn("u", grid=True)(GX, GY))
    Um = np.asarray(wm.fn("u", grid=True)(GX, GY))
    assert float(np.max(np.abs(Um + U))) < 1e-9


def test_the_bare_well_refuses_its_saddle_and_seeds_escape_it():
    cold = sel.Program(SRC.replace(" seeds 3", "")).run("well")
    assert not cold.converged
    assert "saddle" in (cold.note or "")
    seeded = sel.Program(SRC).run("well")
    assert seeded.converged
    assert float(seeded.objective) < 1e-8
