"""Independent closed-form reference and 3D streamline integrator for the
steady axisymmetric 3D Navier-Stokes (Burgers-Rott) vortex family."""
import numpy as np
from scipy.integrate import solve_ivp

GAM = 2.0
REGIMES = [
    ("viscous", 0.25, "1. Viscous-dominated (nu = 0.25)"),
    ("balanced", 0.06, "2. Balanced Burgers-Rott (nu = 0.06)"),
    ("stretched", 0.02, "3. Tightly stretched core (nu = 0.02)"),
]


def burgers_rott_g(r, gam=GAM, nu=0.06):
    """Exact closed-form circulation g(r) = r * u_theta(r) with g(0)=0, g(1)=1."""
    alpha = gam / (4.0 * nu)
    r = np.asarray(r, dtype=np.float64)
    return (1.0 - np.exp(-alpha * r**2)) / (1.0 - np.exp(-alpha))


def sel_circulation(w):
    """Return a fast vectorized callable g(r) from a solved SEL witness."""
    v = w["v"]
    rs_grid = np.linspace(0.0, 1.0, 401)
    vals = np.array([float(r**2 + r * (1.0 - r) * v(float(r))) for r in rs_grid])

    def g_fn(r):
        return np.interp(np.clip(r, 0.0, 1.0), rs_grid, vals)

    return g_fn


def velocity_3d(pos, g_fn, gam=GAM):
    """Evaluate 3D incompressible velocity u(x, y, z) = (ux, uy, uz)."""
    x, y, z = pos
    r2 = x * x + y * y
    r = np.sqrt(r2)
    ur_over_r = -0.5 * gam
    if r > 1e-6:
        utheta_over_r = float(g_fn(r)) / r2
    else:
        utheta_over_r = 0.0
    ux = ur_over_r * x - utheta_over_r * y
    uy = ur_over_r * y + utheta_over_r * x
    uz = gam * z
    return np.array([ux, uy, uz], dtype=np.float64)


def integrate_streamline(x0, g_fn, gam=GAM, t_max=1.35, n_pts=140):
    """Integrate a 3D fluid parcel trajectory dx/dt = u(x) using RK45."""
    t_eval = np.linspace(0.0, t_max, n_pts)
    sol = solve_ivp(
        lambda _t, p: velocity_3d(p, g_fn, gam),
        (0.0, t_max),
        np.asarray(x0, dtype=np.float64),
        t_eval=t_eval,
        rtol=1e-7,
        atol=1e-9,
    )
    pts = sol.y.T
    # Local angular speed |u_theta / r| for teal -> orange coloring
    r = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
    omega = np.where(r > 1e-4, np.array([float(g_fn(ri)) for ri in r]) / np.maximum(r**2, 1e-8), 0.0)
    return pts, omega
