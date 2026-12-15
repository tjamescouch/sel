"""The Maxwell example: the tensor-form least-squares solve agrees with the
independent FDTD (Yee) reference (examples/maxwell/reference.py), and the
program's eta/epsilon contractions equal explicit numpy einsums of the
solved tensor."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "maxwell"

_spec = importlib.util.spec_from_file_location("maxwell_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

OM = 2 * np.pi * 1.5
SIG = 0.12
TEND = 0.5


def test_maxwell_matches_fdtd_and_einsum():
    p = sel.load(EX / "maxwell.sel",
                 data=dict(om=OM, sg=SIG, Tend=TEND,
                           eta=reference.ETA, eps=reference.EPS))
    w = p.run("em", via="newton disc p: cheb(8, 12, 12) disc q: cheb(8, 12, 12) "
                        "disc r: cheb(8, 12, 12) quad 16")
    assert w.converged

    # the program's index contractions vs numpy einsum, at spot points
    Ffn, Fup, Ftil = w.fn("F"), w.fn("Fup"), w.fn("Ftil")
    for (t, x, y) in [(0.13, 0.35, 0.6), (0.4, 0.52, 0.44)]:
        Fm = np.asarray(Ffn(t, x, y))
        assert np.abs(Fm + Fm.T).max() < 1e-14
        np.testing.assert_allclose(np.asarray(Fup(t, x, y)),
                                   np.einsum("mp,nq,pq->mn", reference.ETA,
                                             reference.ETA, Fm), atol=1e-14)
        np.testing.assert_allclose(np.asarray(Ftil(t, x, y)),
                                   0.5 * np.einsum("mpq,pq->m", reference.EPS, Fm),
                                   atol=1e-14)

    # the field vs the Yee reference, at the Yee grid's staggered points
    n = 180
    Ex, Ey, Bz, c, v, dt = reference.yee_fdtd(n, TEND, OM, SIG)
    fns = [w.fn(nm, grid=True) for nm in ("f1", "f2", "f3")]
    Ex_s, Ey_s, Bz_s = reference.eval_at_yee(*fns, n, TEND, dt, c, v)
    for a, b in [(Ex_s, Ex), (Ey_s, Ey), (Bz_s, Bz)]:
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 5e-2
