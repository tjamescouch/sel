"""The routes example's claims, pinned: the best route survives an
independent polish, and the unstable class's escape is measured."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "routes"
_spec = importlib.util.spec_from_file_location("routes_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

SRC = (EX / "routes.sel").read_text()
XS = np.linspace(0.0, 1.0, 1201)


def _path(w, base):
    h = w.fn("h")
    return np.array([(base(x) + float(h(x))) * x * (1.0 - x) for x in XS])


def test_the_south_route_survives_an_independent_polish():
    w = sel.Program(SRC).run("south")
    assert w.converged
    ys = _path(w, lambda x: -2.0)
    Jf = reference.cost(XS, ys)
    assert abs(float(w.objective) - Jf) < 1e-3
    xp, yp = reference.polish(XS, ys)
    assert Jf - reference.cost(xp, yp) < 6e-3


def test_the_nsn_seed_slides_out_of_its_class():
    w = sel.Program(SRC).run("weave_nsn")
    assert w.converged
    ys = _path(w, lambda x: 2.6 * np.sin(3.0 * np.pi * x))
    sgn = np.sign(ys[np.abs(ys) > 0.02])
    assert 1 + int(np.sum(np.diff(sgn) != 0)) == 2   # two lobes, not three
