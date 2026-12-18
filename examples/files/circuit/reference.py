"""Independent references for the circuit example: the ladder's
continued-fraction resistance, the exact nodal solve, Kirchhoff's current
law assembled directly (and scipy's Newton on it), stiff Radau integration
of the rectifier, and the tunnel diode's load-line roots."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

# -- the diode bridge: Vs --Rs-- a, bridge D1: a->p, D2: gnd->p, D3: q->a,
#    D4: q->gnd, load RL between p and q, bleeders GB from p and q to ground
VS, RS, RL, GB = 5.0, 100.0, 1000.0, 1e-6
ISAT, VT = 1e-9, 0.025

# -- the rectifier: vs(t) = VM sin(2 pi t) --diode-- v(t) across C and R
C_F, R_LOAD, VM, ISAT_R, VT_R, T_END = 0.5, 4.0, 2.0, 1e-2, 0.12, 3.0

# -- the tunnel diode: i(v) = v^3 - 1.5 v^2 + 0.6 v, battery Vb behind Rb
VB, RB = 1.02, 10.0


def ladder_network(n):
    """n sections of 1-ohm series / 1-ohm shunt; unit current into node 0."""
    rows, g = [], []
    for k in range(n):
        r = np.zeros(n); r[k] = 1.0
        rows.append(r); g.append(1.0)
    for k in range(n - 1):
        r = np.zeros(n); r[k] = 1.0; r[k + 1] = -1.0
        rows.append(r); g.append(1.0)
    I = np.zeros(n); I[0] = 1.0
    return np.array(rows), np.array(g), I


def ladder_reff(n):
    """Input resistance by the continued fraction R_k = 1 || (1 + R_{k-1});
    the infinite ladder tends to (sqrt(5) - 1) / 2."""
    R = 1.0
    for _ in range(n - 1):
        R = (1.0 + R) / (2.0 + R)
    return R


def nodal_solve(B, g, I):
    """Kirchhoff by linear algebra: the G-Laplacian solved directly."""
    return np.linalg.solve(B.T @ np.diag(g) @ B, I)


def bridge_network():
    Br = np.array([[-1., 0., 0.],      # Rs from the source to node a
                   [0., 1., -1.],      # the load, p to q
                   [0., 1., 0.],       # bleeder at p
                   [0., 0., 1.]])      # bleeder at q
    sr = np.array([VS, 0., 0., 0.])
    gr = np.array([1 / RS, 1 / RL, GB, GB])
    Bd = np.array([[1., -1., 0.],      # D1 a -> p
                   [0., -1., 0.],      # D2 gnd -> p
                   [-1., 0., 1.],      # D3 q -> a
                   [0., 0., 1.]])      # D4 q -> gnd
    sd = np.zeros(4)
    return Br, sr, gr, Bd, sd


def diode_i(dv, isat=ISAT, vt=VT):
    return isat * (np.exp(np.clip(np.asarray(dv, float) / vt, None, 60)) - 1)


def bridge_kcl(v):
    """Kirchhoff's current law at the three free nodes, assembled with no
    optimization in sight."""
    Br, sr, gr, Bd, sd = bridge_network()
    return Br.T @ (gr * (Br @ v + sr)) + Bd.T @ diode_i(Bd @ v + sd)


def bridge_newton(v0):
    """scipy's Newton (fsolve) on the KCL equations from a given start.
    Returns (root, ok): from a poor start it genuinely fails, which is the
    convergence folklore SPICE's gmin/source stepping exists to patch."""
    v, info, ok, _ = fsolve(bridge_kcl, np.asarray(v0, float), xtol=1e-13,
                            full_output=True)
    return v, ok == 1 and np.max(np.abs(bridge_kcl(v))) < 1e-9


def rectifier_ivp(ts):
    def rhs(t, y):
        dv = VM * np.sin(2 * np.pi * t) - y[0]
        return [(diode_i(dv, ISAT_R, VT_R) - y[0] / R_LOAD) / C_F]
    sol = solve_ivp(rhs, [0, T_END], [0.0], method="Radau",
                    rtol=1e-10, atol=1e-12, dense_output=True)
    return sol.sol(np.asarray(ts))[0]


def tunnel_i(v):
    v = np.asarray(v, float)
    return v**3 - 1.5 * v**2 + 0.6 * v


def tunnel_cocontent(v):
    v = np.asarray(v, float)
    return v**4 / 4 - 0.5 * v**3 + 0.3 * v**2 + (v - VB)**2 / (2 * RB)


def tunnel_roots():
    """All real operating points: load line (VB - v) / RB = i(v)."""
    r = np.roots([1.0, -1.5, 0.6 + 1 / RB, -VB / RB])
    return np.sort(r[np.abs(r.imag) < 1e-9].real)


def tunnel_settle(v0, c=1.0, t_end=400.0):
    sol = solve_ivp(lambda t, y: [((VB - y[0]) / RB - tunnel_i(y[0])) / c],
                    [0, t_end], [float(v0)], rtol=1e-10, atol=1e-12)
    return float(sol.y[0, -1])
