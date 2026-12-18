"""The Turing-pattern example: the SEL scan equals the plain numpy reference
loop (examples/files/turing/reference.py) step for step, and the inverse problem
recovers the true feed/kill rates by differentiating through the rollout."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "turing"

_spec = importlib.util.spec_from_file_location("turing_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

N, T = 48, 400
DT, DU, DV = 1.0, 0.16, 0.08
F, K = 0.0367, 0.0649
T0, W = 300, 20


def test_scan_matches_numpy_and_fit_recovers_rates():
    A = reference.laplacian_matrix(N)
    U0, V0 = reference.seeded_start(N, [(N // 2, N // 2)], seed=3)
    # A is handed only to the numpy reference: the program builds its own in
    # SEL, (j = mod(i +- 1, n)) wrapping the off-diagonals around the torus
    p = sel.Program((EX / "turing.sel").read_text(),
                    data=dict(n=N, U0=U0, V0=V0, dt=DT, Du=DU, Dv=DV,
                              f=F, k=K, T=T, T0=T0, W=W,
                              th0=np.array([0.05, 0.05])))

    assert np.array_equal(np.asarray(p.eval("A")), A)     # the SEL build is exact
    U, V = reference.rollout(U0, V0, A, DT, DU, DV, F, K, T)
    assert np.abs(np.asarray(p.eval(f"U[{T}]")) - U).max() < 1e-11
    assert np.abs(np.asarray(p.eval(f"V[{T}]")) - V).max() < 1e-11

    w = p.run("fit")
    assert w.converged
    assert np.abs(np.asarray(w["th"]) - [F, K]).max() < 1e-6
