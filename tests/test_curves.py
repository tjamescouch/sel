"""The curves example's checks, compact: each classic against its closed
form -- catenary (with the length equality certified), Snell's invariant on
the Fermat ray's free arcs, and the cycloid on the branch that dips below
its destination."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "curves"
_spec = importlib.util.spec_from_file_location("curves_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402

XS = np.linspace(0.0, 1.0, 201)


def bubble(w, base):
    v = w["v"]
    return base + XS * (1 - XS) * np.array([float(v(x)) for x in XS])


def test_chain_hangs_in_a_catenary():
    w = sel.Program((here / "catenary.sel").read_text(),
                    data=dict(slack=1.2)).run("energy")
    assert w.converged and w.violation < 1e-6
    y = bubble(w, 0.0)
    assert np.abs(y - reference.catenary_y(1.2, XS)).max() < 1e-6
    assert abs(w.objective - reference.catenary(1.2)[3]) < 1e-6


def test_ray_rides_the_road_and_obeys_snell():
    w = sel.Program((here / "fermat.sel").read_text(),
                    data=dict(bend=5.0, h0=0.3, h1=0.3)).run("ray")
    assert w.converged
    y = bubble(w, 0.3)
    assert np.mean(np.abs(y) < 1e-3) > 0.15      # pinned on the road
    assert y.min() > -1e-2                       # collocated bound: small dips only
    assert reference.snell_spread(XS, y, 5.0) < 2e-2


def test_bead_rides_the_through_the_bottom_cycloid():
    w = sel.Program((here / "brachistochrone.sel").read_text(),
                    data=dict(depth=0.3)).run("time")
    assert w.converged
    T, _, _ = reference.cycloid(0.02, 0.3)
    assert abs(w.objective - T) / T < 1e-3
    y = bubble(w, 0.02 * (1 - XS) + 0.3 * XS)
    assert np.abs(y - reference.cycloid_y(0.02, 0.3, XS)).max() < 5e-3
    assert y.max() > 0.3                         # depth/width < 2/pi: it overshoots
