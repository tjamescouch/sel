"""Merton's problem three ways -- about 2 minutes: the same stochastic
control problem solved in path space (a policy optimised over sampled
Wiener paths), by dynamic programming (the HJB equation as a least-squares
system), and in closed form (reference.py). The verification theorem says
all three must agree, and they do; each route exercises a different part
of the language, so the agreement is the check.

    python examples/files/merton/run.py              # writes merton.png
    python examples/files/merton/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
T = 16                                     # path-space time steps


# ---------------------------------------------------------------- solve

def solve():
    # route 1, path space: learn the policy on 4,096 sampled paths
    t0 = time.time()
    tv = np.arange(T + 1) / T
    wp = sel.Program((here / "policy.sel").read_text(),
                     data=dict(T=T, zs=np.zeros(T), tv=tv,
                               dw=np.exp(-reference.RHO * tv))).run("act")
    print(wp)
    print(f"[paths: {time.time() - t0:.1f} s]")

    # route 2, dynamic programming: adam from the terminal condition
    # (the via line in hjb.sel), then a newton polish for the certificate
    t0 = time.time()
    h0 = np.zeros((6, 6))
    h0[0, 0] = np.exp(-reference.RHO)      # h(1, x) = e^(-rho): start where the PDE is pinned
    prog = sel.Program((here / "hjb.sel").read_text())
    w1 = prog.run("hjb", start={"h": h0, "pc": np.zeros((4, 4)), "qc": np.zeros((6, 6))})
    wh = prog.run("hjb", via="newton disc h: cheb(6, 6) disc pc: cheb(4, 4) "
                             "disc qc: cheb(6, 6) quad 20",
                  start={k: w1[k].coefficients for k in ("h", "pc", "qc")})
    print(wh)
    print(f"[hjb: {time.time() - t0:.1f} s, adam residual {float(w1.objective):.1e} "
          f"-> newton residual {float(wh.objective):.1e}]")
    return wp, wh


def policies(wp, wh):
    """Both learned policies as plain vectorised functions of (t, log wealth)."""
    p, q = wp["p"], wp["q"]
    pc, qc = wh["pc"], wh["qc"]

    def grid(fn):
        return lambda t, l: np.asarray(fn(np.full_like(np.asarray(l, float), t),
                                          np.asarray(l, float)))
    path_pi = lambda t, l: np.asarray(p(np.full_like(np.asarray(l, float), t), np.tanh(l)))
    path_cr = lambda t, l: np.exp(np.asarray(q(np.full_like(np.asarray(l, float), t), np.tanh(l))))
    hjb_pi, hjb_cr = grid(pc), (lambda t, l: np.exp(grid(qc)(t, l)))
    return path_pi, path_cr, hjb_pi, hjb_cr


# ---------------------------------------------------------------- check

def check(wp, wh):
    path_pi, path_cr, hjb_pi, hjb_cr = policies(wp, wh)

    # the reference checks itself: closed-form f against its ODE
    g = reference.f_ode()
    ts = np.linspace(0, 1, 11)
    assert np.max(np.abs(reference.f(ts) - g(ts))) < 1e-8

    # route 1 against route 3, where it counts: on fresh paths of the same
    # discrete market, the learned policy must match the closed-form policy's
    # value -- and may beat it slightly, since it is tuned to the discrete game
    assert wp.converged
    J_sel = reference.J(path_pi, path_cr, T)
    J_ref = reference.J(reference.closed_pi, reference.closed_cr, T)
    regret = J_ref - J_sel
    print(f"fresh paths: learned {J_sel:.4f}, closed-form policy {J_ref:.4f}, "
          f"regret {regret:+.5f}")
    assert regret < 1e-3, regret
    assert regret > -1e-2, regret
    # the value gap to the continuous optimum is time discretisation, O(dt)
    assert abs(J_sel - reference.value(0, 1)) < 0.06

    # the policy itself, on the region the paths visit
    lw = reference.paths(reference.closed_pi, reference.closed_cr, T)
    ep, ec = [], []
    for s in range(T):
        t = s / T
        band = np.quantile(lw[:, s], [0.1, 0.3, 0.5, 0.7, 0.9])
        ep.append(np.abs(path_pi(t, band) - reference.pi_star()).max())
        ec.append(np.abs(path_cr(t, band) * reference.f(t) - 1).max())
    print(f"on-tube policy: max |pi err| {max(ep):.3f}, max rel c err {max(ec):.3f}")
    assert max(ep) < 0.25 and max(ec) < 0.05

    # route 2 against route 3, everywhere: value and both controls to ~1e-4
    assert wh.converged
    assert float(wh.objective) < 1e-8
    tt, xx = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-0.6, 0.6, 7))
    h_ref = np.exp(-reference.RHO * tt) * reference.f(tt) ** 2
    h_hat = np.asarray(wh["h"](tt.ravel(), xx.ravel())).reshape(tt.shape)
    pi_hat = hjb_pi(0, xx[:, 0])  # spot check reshaped below over the grid
    pi_grid = np.asarray(wh["pc"](tt.ravel(), xx.ravel())).reshape(tt.shape)
    cr_grid = np.exp(np.asarray(wh["qc"](tt.ravel(), xx.ravel())).reshape(tt.shape))
    print(f"hjb vs closed form: rel h err {np.abs(h_hat / h_ref - 1).max():.1e}, "
          f"|pi err| {np.abs(pi_grid - reference.pi_star()).max():.1e}, "
          f"rel c err {np.abs(cr_grid * reference.f(tt) - 1).max():.1e}")
    assert np.abs(h_hat / h_ref - 1).max() < 1e-3
    assert np.abs(pi_grid - reference.pi_star()).max() < 1e-3
    assert np.abs(cr_grid * reference.f(tt) - 1).max() < 1e-3

    # and the triangle closes: route 1 against route 2 on the tube
    dpi = max(np.abs(path_pi(s / T, np.quantile(lw[:, s], [0.25, 0.5, 0.75]))
                     - hjb_pi(s / T, np.quantile(lw[:, s], [0.25, 0.5, 0.75]))).max()
              for s in range(T))
    print(f"paths vs hjb on the tube: max |pi gap| {dpi:.3f}")
    assert dpi < 0.25
    print("all checks passed")


# ---------------------------------------------------------------- draw

def draw(wp, wh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path_pi, path_cr, hjb_pi, hjb_cr = policies(wp, wh)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    fig.suptitle("Merton's problem three ways: sampled paths, the HJB equation, "
                 "and the closed form agree", fontsize=13)

    # wealth under the learned policy
    ax = axes[0, 0]
    lw = reference.paths(path_pi, path_cr, T, n=2048, seed=3)
    tg = np.arange(T + 1) / T
    w = np.exp(lw)
    for lo, hi, a in ((5, 95, 0.15), (25, 75, 0.3)):
        ax.fill_between(tg, np.percentile(w, lo, axis=0),
                        np.percentile(w, hi, axis=0), color="tab:blue", alpha=a, lw=0)
    ax.plot(tg, np.median(w, axis=0), color="tab:blue", lw=2, label="median")
    for i in range(8):
        ax.plot(tg, w[i], color="k", lw=0.6, alpha=0.5)
    ax.set_title("wealth under the learned policy (2,048 fresh paths)")
    ax.set_xlabel("t"), ax.set_ylabel("W"), ax.legend(frameon=False)

    # the allocation, three ways
    ax = axes[0, 1]
    lw_ref = reference.paths(reference.closed_pi, reference.closed_cr, T)
    ts = np.arange(T) / T
    med = np.array([np.median(lw_ref[:, s]) for s in range(T)])
    band = np.array([[np.quantile(lw_ref[:, s], q) for q in (0.1, 0.9)] for s in range(T)])
    ax.fill_between(ts, [float(path_pi(t, a)) for t, a in zip(ts, band[:, 0])],
                    [float(path_pi(t, b)) for t, b in zip(ts, band[:, 1])],
                    color="tab:blue", alpha=0.25, lw=0, label="paths (10-90% of wealth)")
    ax.plot(ts, [float(path_pi(t, m)) for t, m in zip(ts, med)],
            color="tab:blue", lw=2, label="paths (median wealth)")
    ax.plot(ts, [float(hjb_pi(t, m)) for t, m in zip(ts, med)],
            color="tab:red", lw=2, ls="--", label="HJB")
    ax.axhline(reference.pi_star(), color="k", lw=1, label="closed form (mu-r)/(gam sig^2)")
    ax.set_ylim(0, 0.7)
    ax.set_title("fraction in the risky asset")
    ax.set_xlabel("t"), ax.set_ylabel("pi"), ax.legend(frameon=False, fontsize=8)

    # the consumption rate, three ways
    ax = axes[1, 0]
    ax.plot(ts, [float(path_cr(t, m)) for t, m in zip(ts, med)],
            color="tab:blue", lw=2, label="paths")
    ax.plot(ts, [float(hjb_cr(t, m)) for t, m in zip(ts, med)],
            color="tab:red", lw=2, ls="--", label="HJB")
    ax.plot(ts, 1 / reference.f(ts), color="k", lw=1, label="closed form 1/f(t)")
    ax.set_title("consumption rate c / W")
    ax.set_xlabel("t"), ax.set_ylabel("c/W"), ax.legend(frameon=False)

    # the value function
    ax = axes[1, 1]
    ws = np.linspace(0.55, 1.95, 80)
    V_hjb = -np.asarray(wh["h"](np.zeros_like(ws), np.log(ws))) / ws
    ax.plot(ws, V_hjb, color="tab:red", lw=2, label="HJB: -h(0, log W)/W")
    ax.plot(ws, reference.value(0, ws), color="k", lw=1, ls="--", label="closed form")
    J_sel = reference.J(path_pi, path_cr, T)
    ax.plot([1.0], [J_sel], "o", color="tab:blue",
            label=f"paths: J = {J_sel:.3f} (dt = 1/{T})")
    ax.set_title("the value function V(0, W)")
    ax.set_xlabel("W"), ax.set_ylabel("V"), ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(here / "merton.png", dpi=110)
    print(f"wrote {here / 'merton.png'}")


if __name__ == "__main__":
    wp, wh = solve()
    check(wp, wh)
    if "--no-plot" not in sys.argv:
        draw(wp, wh)
