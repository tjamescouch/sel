"""Independent references for examples/files/lqr: the backward Riccati recursion
(dynamic programming), and the rollout that both routes share.

The convention matches lqr.sel: stage cost on the successor state,

    J = sum_{t=0}^{H-1} (x_{t+1}' Q x_{t+1} + u_t' R u_t) + x_H' Qf x_H,

so the cost-to-go satisfies V_H(x) = x' Qf x and, with M = Q + P_{t+1},

    K_t = (R + B' M B)^{-1} B' M A
    P_t = (A - B K_t)' M (A - B K_t) + K_t' R K_t.
"""
import numpy as np

H = 40
DT = 0.1
A = np.array([[1.0, DT], [0.0, 1.0]])
B = np.array([[0.5 * DT * DT], [DT]])
Q = np.array([[10.0, 0.0], [0.0, 1.0]])
R = np.array([[0.5]])
QF = np.array([[50.0, 0.0], [0.0, 10.0]])
X0 = np.array([1.0, 0.0])


def riccati_gains(h=H):
    """The time-varying feedback gains K_t, by dynamic programming."""
    P = QF.copy()
    gains = []
    for _ in range(h):
        M = Q + P
        K = np.linalg.solve(R + B.T @ M @ B, B.T @ M @ A)
        P = (A - B @ K).T @ M @ (A - B @ K) + K.T @ R @ K
        gains.append(K)
    return gains[::-1]


def rollout(controls, h=H):
    """States and objective for a given open-loop control sequence."""
    x = np.empty((h + 1, 2))
    x[0] = X0
    obj = 0.0
    for t in range(h):
        u = float(controls[t])
        x[t + 1] = A @ x[t] + B[:, 0] * u
        obj += float(x[t + 1] @ Q @ x[t + 1]) + float(R[0, 0]) * u * u
    obj += float(x[h] @ QF @ x[h])
    return x, obj


def riccati_controls(h=H):
    """Close the loop on the gains: the DP-optimal control sequence."""
    gains = riccati_gains(h)
    x = X0.copy()
    controls = []
    for t in range(h):
        u = float(-(gains[t] @ x)[0])
        controls.append(u)
        x = A @ x + B[:, 0] * u
    return np.array(controls)
