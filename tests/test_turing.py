"""The Turing-pattern example: the SEL scan equals a plain numpy loop step
for step, and the inverse problem recovers the true feed/kill rates by
differentiating through the rollout."""
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "turing"

N, T = 48, 400
DT, DU, DV = 1.0, 0.16, 0.08
F, K = 0.0367, 0.0649
T0, W = 300, 20


def setup():
    A = (np.diag(-2.0 * np.ones(N)) + np.diag(np.ones(N - 1), 1)
         + np.diag(np.ones(N - 1), -1))
    A[0, -1] = A[-1, 0] = 1.0
    rng = np.random.default_rng(3)
    U0 = np.ones((N, N))
    V0 = np.zeros((N, N))
    c = N // 2
    U0[c - 4:c + 4, c - 4:c + 4] = 0.50
    V0[c - 4:c + 4, c - 4:c + 4] = 0.25
    U0 += 0.02 * rng.standard_normal((N, N))
    V0 += 0.02 * np.abs(rng.standard_normal((N, N)))
    return A, U0, V0


def test_scan_matches_numpy_and_fit_recovers_rates():
    A, U0, V0 = setup()
    p = sel.Program((EX / "turing.sel").read_text(),
                    data=dict(A=A, U0=U0, V0=V0, dt=DT, Du=DU, Dv=DV,
                              f=F, k=K, T=T, T0=T0, W=W,
                              th0=np.array([0.05, 0.05])))

    U, V = U0.copy(), V0.copy()
    for _ in range(T):
        lu, lv = A @ U + U @ A, A @ V + V @ A
        U, V = (U + DT * (DU * lu - U * V ** 2 + F * (1 - U)),
                V + DT * (DV * lv + U * V ** 2 - (F + K) * V))
    assert np.abs(np.asarray(p.eval(f"U[{T}]")) - U).max() < 1e-11
    assert np.abs(np.asarray(p.eval(f"V[{T}]")) - V).max() < 1e-11

    w = p.run("fit")
    assert w.converged
    assert np.abs(np.asarray(w["th"]) - [F, K]).max() < 1e-6
