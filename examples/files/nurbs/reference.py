"""Independent sel-free NURBS reference: pure numpy Cox-de Boor basis
evaluation, surface fitting objective, exact analytical linear least-squares
B-spline solve, and scipy L-BFGS-B rational NURBS solve."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

U = np.array([0.0, 0.0, 0.0, 0.0, 0.22, 0.50, 0.78, 1.0, 1.0, 1.0, 1.0])
V = np.array([0.0, 0.0, 0.0, 0.0, 0.28, 0.68, 1.0, 1.0, 1.0, 1.0])
NU, NV = 7, 6
M = 20
LAM_W = 1e-4


def basis_matrix(knots: np.ndarray, degree: int, ts: np.ndarray) -> np.ndarray:
    """Evaluate all Cox-de Boor B-spline basis functions of `degree` at `ts`."""
    ts = np.asarray(ts, dtype=float)
    n_spans = len(knots) - 1
    B = np.zeros((len(ts), n_spans), dtype=float)
    for i in range(n_spans):
        a, b = knots[i], knots[i + 1]
        B[:, i] = ((ts >= a) & (ts < b)) | ((ts >= 1.0) & (a < 1.0) & (b >= 1.0))
    for p in range(1, degree + 1):
        n_cur = len(knots) - p - 1
        nxt = np.zeros((len(ts), n_cur), dtype=float)
        for i in range(n_cur):
            d1 = knots[i + p] - knots[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            if d1 > 0.0:
                nxt[:, i] += ((ts - knots[i]) / d1) * B[:, i]
            if d2 > 0.0:
                nxt[:, i] += ((knots[i + p + 1] - ts) / d2) * B[:, i + 1]
        B = nxt
    return B


def target_surface(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Target calla-lily surface T(u, v) in R^3, shape (..., 3)."""
    th = (u - 0.5) * 1.92 * np.pi + 0.42 * v
    bump = np.exp(-(((u - 0.5) ** 2) / 0.03 + ((v - 0.92) ** 2) / 0.025))
    rad = (0.16
           + 1.18 * (v ** 1.42) * (1.0 + 0.34 * np.cos(2.0 * np.pi * (u - 0.5)))
           + 0.18 * (v ** 3) * (1.0 + np.cos(2.0 * np.pi * (u - 0.5)))
           + 0.30 * bump)
    x = rad * np.cos(th)
    y = rad * np.sin(th)
    z = (-1.10 + 2.15 * v
         + 0.58 * (v ** 2) * np.cos(np.pi * (2.0 * u - 1.0))
         - 0.36 * (v ** 3.2) * (1.0 + 0.85 * np.cos(2.0 * np.pi * (u - 0.5)))
         + 0.22 * bump)
    return np.stack([x, y, z], axis=-1)


def eval_nurbs(P: np.ndarray, W: np.ndarray, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
    """Evaluate the bicubic rational NURBS surface on grid (us, vs) -> (len(us), len(vs), 3)."""
    BU = basis_matrix(U, 3, us)
    BV = basis_matrix(V, 3, vs)
    D = np.einsum("ki,lj,ij->kl", BU, BV, W)
    H = np.einsum("ki,lj,ij,ijc->klc", BU, BV, W, P)
    return H / D[..., None]


def fit_mse(P: np.ndarray, W: np.ndarray) -> float:
    qs = np.linspace(0.0, 1.0, M)
    uu, vv = np.meshgrid(qs, qs, indexing="ij")
    T = target_surface(uu, vv)
    S = eval_nurbs(P, W, qs, qs)
    return float(np.mean(np.sum((S - T) ** 2, axis=-1)))


def solve_bspline_exact() -> tuple[np.ndarray, float]:
    """Closed-form linear least-squares B-spline control net (W = 1)."""
    qs = np.linspace(0.0, 1.0, M)
    BU = basis_matrix(U, 3, qs)
    BV = basis_matrix(V, 3, qs)
    uu, vv = np.meshgrid(qs, qs, indexing="ij")
    T = target_surface(uu, vv).reshape(M * M, 3)
    A = np.kron(BU, BV)
    P_flat, *_ = np.linalg.lstsq(A, T, rcond=None)
    P = P_flat.reshape(NU, NV, 3)
    return P, fit_mse(P, np.ones((NU, NV)))


def solve_nurbs_scipy() -> tuple[np.ndarray, np.ndarray, float]:
    """Independent scipy L-BFGS-B solve of the rational NURBS fitting problem."""
    qs = np.linspace(0.0, 1.0, M)
    BU = basis_matrix(U, 3, qs)
    BV = basis_matrix(V, 3, qs)
    uu, vv = np.meshgrid(qs, qs, indexing="ij")
    T = target_surface(uu, vv)

    u0, v0 = np.meshgrid(np.linspace(0.0, 1.0, NU), np.linspace(0.0, 1.0, NV), indexing="ij")
    P0 = target_surface(u0, v0)
    x0 = np.concatenate([P0.ravel(), np.zeros(NU * NV)])
    n_p = NU * NV * 3

    def obj_and_grad(x: np.ndarray):
        P = x[:n_p].reshape(NU, NV, 3)
        lw = x[n_p:].reshape(NU, NV)
        W = np.exp(lw)
        D = np.einsum("ki,lj,ij->kl", BU, BV, W)
        H = np.einsum("ki,lj,ij,ijc->klc", BU, BV, W, P)
        S = H / D[..., None]
        R = S - T
        loss = float(np.mean(np.sum(R ** 2, axis=-1)) + LAM_W * np.sum(lw ** 2))
        dS = (2.0 / (M * M)) * R
        dH = dS / D[..., None]
        dD = -np.sum(dS * S, axis=-1) / D
        dP = np.einsum("ki,lj,ij,klc->ijc", BU, BV, W, dH)
        dW = (np.einsum("ki,lj,ijc,klc->ij", BU, BV, P, dH)
              + np.einsum("ki,lj,kl->ij", BU, BV, dD))
        dlw = dW * W + 2.0 * LAM_W * lw
        return loss, np.concatenate([dP.ravel(), dlw.ravel()])

    res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 1000})
    assert res.success, res.message
    P = res.x[:n_p].reshape(NU, NV, 3)
    lw = res.x[n_p:].reshape(NU, NV)
    return P, np.exp(lw), float(res.fun)
