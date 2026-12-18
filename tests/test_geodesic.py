"""The geodesic example: the energy-minimising fan satisfies the geodesic
ODE of the bump metric, and the half-plane fan matches hyperbolic geometry's
closed forms -- both via examples/files/geodesic/reference.py."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "geodesic"

_spec = importlib.util.spec_from_file_location("geodesic_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

T = 64
AMP, S = 0.55, 0.45


def fan(PA, PB):
    ts = np.linspace(0, 1, T + 1)
    return ts, ((1 - ts)[None, :, None] * PA[:, None]
                + ts[None, :, None] * PB[:, None])


def test_bump_fan_satisfies_geodesic_ode():
    K = 4
    ys = np.linspace(-0.8, 0.8, K)
    PA = np.stack([-1.5 * np.ones(K), ys], 1)
    PB = np.stack([+1.5 * np.ones(K), ys], 1)
    ts, line = fan(PA, PB)
    # the program carries a default fan; the test narrows it by editing
    # the definitions (data for a defined name is shadowed, and warns)
    p = sel.load(EX / "bump.sel").edit(
        K="K = 4",
        T="T = 64",
        ys="ys[k: 0..K-1] = -0.8 + 1.6 * k / (K - 1)",
        Pa="Pa[k: 0..K-1, a: 0..1] = select(a < 0.5, 0 - 1.5, ys[k])",
        Pb="Pb[k: 0..K-1, a: 0..1] = select(a < 0.5, 1.5, ys[k])",
    )
    assert np.allclose(np.asarray(p.eval("Pa")), PA)
    assert np.allclose(np.asarray(p.eval("Pb")), PB)
    w = p.run("geo", start={"p": line})
    assert w.converged
    path = np.asarray(w["p"])

    ode = reference.bump_ode(AMP, S)
    for k in range(K):
        assert reference.bvp_gap(ode, ts, path[k], PA[k], PB[k]) < 1e-3


def test_halfplane_fan_matches_closed_forms():
    K = 3
    PA = np.tile([[-1.5, 0.5]], (K, 1))
    PB = np.stack([np.linspace(0.0, 1.5, K), np.linspace(0.4, 1.2, K)], 1)
    ts, line = fan(PA, PB)
    p = sel.load(EX / "halfplane.sel").edit(
        K="K = 3",
        T="T = 64",
        Pa="Pa[k: 0..K-1, a: 0..1] = select(a < 0.5, 0 - 1.5, 0.5)",
        Pb="Pb[k: 0..K-1, a: 0..1] = select(a < 0.5, 1.5 * k / (K - 1), 0.4 + 0.8 * k / (K - 1))",
    )
    assert np.allclose(np.asarray(p.eval("Pa")), PA)
    assert np.allclose(np.asarray(p.eval("Pb")), PB)
    w = p.run("geo", start={"p": line})
    assert w.converged
    path = np.asarray(w["p"])

    for k in range(K):
        c, r = reference.halfplane_circle(PA[k], PB[k])
        assert np.abs(np.hypot(path[k, :, 0] - c, path[k, :, 1]) - r).max() < 2e-3

    d = reference.halfplane_distance(PA, PB)
    assert abs(w.objective - (d ** 2).sum() / T) < 1e-3 * (d ** 2).sum() / T
