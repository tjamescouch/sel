"""The closed form for Merton's consumption-portfolio problem (CRRA utility,
finite horizon, bequest), and a plain numpy simulator of the discrete-time
market both routes are checked in.

With gamma = 2, mu = 0.08, r = 0.02, sig = 0.3, rho = 0.05, T = 1, kap = 1:

    pi* = (mu - r) / (gamma sig^2)          -- constant in time and wealth
    c*(t, W) = W / f(t),  f' = nu f - 1,  f(T) = kap^(1/gamma)
    V(t, W) = e^(-rho t) f(t)^gamma W^(1-gamma) / (1 - gamma)

f has the closed form below; f_ode() integrates its ODE with scipy instead,
so the formula is itself checked rather than trusted.
"""
import numpy as np
from scipy.integrate import solve_ivp

MU, R, SIG, RHO, GAM, HORIZON, KAP = 0.08, 0.02, 0.30, 0.05, 2.0, 1.0, 1.0


def pi_star():
    """The Merton fraction: constant, whatever the time or wealth."""
    return (MU - R) / (GAM * SIG ** 2)


def nu():
    return (RHO - (1 - GAM) * (R + (MU - R) ** 2 / (2 * GAM * SIG ** 2))) / GAM


def f(t):
    """c*(t, W) = W / f(t)."""
    n = nu()
    return (1 + (KAP ** (1 / GAM) * n - 1) * np.exp(-n * (HORIZON - t))) / n


def f_ode():
    """The same f by integrating f' = nu f - 1 backward from f(T) = kap^(1/gam):
    an independent check on the closed form."""
    sol = solve_ivp(lambda t, y: nu() * y - 1, (HORIZON, 0.0), [KAP ** (1 / GAM)],
                    dense_output=True, rtol=1e-10, atol=1e-12)
    return lambda t: sol.sol(t)[0]


def value(t, w):
    """V(t, W), discounted to time 0."""
    return np.exp(-RHO * t) * f(t) ** GAM * w ** (1 - GAM) / (1 - GAM)


def closed_pi(t, l):
    """The closed-form allocation as a policy over (time, log wealth)."""
    return np.full_like(np.asarray(l, float), pi_star())


def closed_cr(t, l):
    """The closed-form consumption rate c/W as a policy over (time, log wealth)."""
    return np.full_like(np.asarray(l, float), 1.0 / f(t))


def paths(pi_fn, cr_fn, steps, n=4096, seed=7):
    """Log wealth under a policy in the discrete market (log-Euler, the same
    scheme the sel program uses): an (n, steps+1) array."""
    rng = np.random.default_rng(seed)
    dt = HORIZON / steps
    lw = np.zeros((n, steps + 1))
    for s in range(steps):
        t = s * dt
        a, cr = pi_fn(t, lw[:, s]), cr_fn(t, lw[:, s])
        lw[:, s + 1] = lw[:, s] + (R + (MU - R) * a - cr - 0.5 * SIG ** 2 * a ** 2) * dt \
            + SIG * np.sqrt(dt) * a * rng.standard_normal(n)
    return lw


def J(pi_fn, cr_fn, steps, n=16384, seed=11):
    """Expected discounted utility of a policy on fresh paths of the discrete
    market (gamma = 2: u(c) = -1/c, bequest kap u(W_T)). Fixed seed, so two
    policies are compared on the same noise."""
    rng = np.random.default_rng(seed)
    dt = HORIZON / steps
    l = np.zeros(n)
    total = np.zeros(n)
    for s in range(steps):
        t = s * dt
        a, cr = pi_fn(t, l), cr_fn(t, l)
        total += -np.exp(-RHO * t) * np.exp(-l) / cr * dt
        l = l + (R + (MU - R) * a - cr - 0.5 * SIG ** 2 * a ** 2) * dt \
            + SIG * np.sqrt(dt) * a * rng.standard_normal(n)
    return float(np.mean(total - KAP * np.exp(-l - RHO * HORIZON)))
