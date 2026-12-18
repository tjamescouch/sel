"""Trace the Markowitz efficient frontier -- about a minute: two sweeps and
a tangency solve -- then check every portfolio against the closed forms
(KKT system, two-fund theorem, S^-1 (mu - rf)) and the long-only mandate
against an independent scipy SLSQP solve; draw the frontier and the
long-only transition map.

    python examples/files/frontier/run.py              # writes frontier.png
    python examples/files/frontier/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N, RF = 8, 0.02


# ---------------------------------------------------------------- setup

def setup():
    mu, S, R = reference.instance(N)
    rts = np.linspace(0.0, 0.11, 12)         # target returns, decimal / year
    return mu, S, rts


# ---------------------------------------------------------------- solve

def solve(mu, S, rts):
    p = sel.Program((here / "frontier.sel").read_text(),
                    data=dict(N=N, mu=mu, S=S, rt=float(rts[0]), rf=RF))
    t0 = time.time()
    free = p.sweep("port", rt=list(rts))      # the unconstrained frontier
    long = p.sweep("long", rt=list(rts))      # the long-only mandate
    tan = p.run("sharpe", start={"w": np.full(N, 1.0 / N)})
    print(tan)
    print(f"[{time.time() - t0:.1f} s: {2 * len(rts)} constrained portfolios "
          f"swept + the tangency argmax]")
    return free, long, tan


# ---------------------------------------------------------------- check

def check(free, long, tan, mu, S, rts):
    # every swept portfolio solved its KKT system
    wfree = np.asarray(free["w"])
    kkt = np.stack([reference.minvar(mu, S, rt) for rt in rts])
    dk = np.abs(wfree - kkt).max()
    assert dk < 1e-6, dk
    # the two-fund theorem: variance is an exact quadratic in the target
    dv = np.abs(np.asarray(free.objective) - reference.frontier_variance(mu, S, rts)).max()
    assert dv < 1e-6, dv
    # the tangency portfolio equals S^-1 (mu - rf), normalized
    dt = np.abs(np.asarray(tan["w"]) - reference.tangency(mu, S, RF)).max()
    assert dt < 1e-6, dt
    # the long-only mandate agrees with an independent scipy solve,
    # and costs variance exactly where it binds
    wlong = np.asarray(long["w"])
    assert wlong.min() > -1e-9
    scipy_w = np.stack([reference.long_only(mu, S, rt) for rt in rts])
    dl = np.abs(wlong - scipy_w).max()
    assert dl < 1e-5, dl
    assert np.all(np.asarray(long.objective) >= np.asarray(free.objective) - 1e-8)
    for w in list(free.witnesses.ravel()) + list(long.witnesses.ravel()) + [tan]:
        assert w.converged and w.violation < 1e-6, w
    print(f"all {2 * len(rts) + 1} portfolios: KKT {dk:.1e}, two-fund {dv:.1e}, "
          f"tangency {dt:.1e}, scipy (long-only) {dl:.1e}; all witnesses converged")


# ---------------------------------------------------------------- draw

def draw(free, long, tan, mu, S, rts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=160,
                                  gridspec_kw={"width_ratios": [1.15, 1]})
    wt0 = np.asarray(tan["w"])
    r_grid = np.linspace(rts[0] - 0.02, max(rts[-1], wt0 @ mu) + 0.03, 300)
    pc = 100.0                                # draw in percent
    ax.plot(pc * np.sqrt(reference.frontier_variance(mu, S, r_grid)), pc * r_grid,
            color="#2a6f97", lw=2.0, label="efficient frontier")
    ax.plot(pc * np.sqrt(np.asarray(free.objective)), pc * rts, "o", color="#2a6f97", ms=5)
    ax.plot(pc * np.sqrt(np.asarray(long.objective)), pc * rts, "s--", color="#c17767",
            ms=5, lw=1.4, label="long-only")
    ax.plot(pc * np.sqrt(np.diag(S)), pc * mu, "d", color="0.55", ms=6)
    for k in range(N):
        ax.annotate(f"A{k}", (pc * np.sqrt(S[k, k]), pc * mu[k]), fontsize=8,
                    color="0.45", xytext=(4, 2), textcoords="offset points")
    wt = np.asarray(tan["w"])
    vt, rt_ = np.sqrt(wt @ S @ wt), wt @ mu
    sl = (rt_ - RF) / vt
    x = np.linspace(0, ax.get_xlim()[1], 50)
    ax.plot(x, pc * RF + sl * x, ":", color="0.35", lw=1.2, label="capital market line")
    ax.plot(pc * vt, pc * rt_, "*", color="#1d3557", ms=15, label="tangency (max Sharpe)")
    ax.set_xlabel("volatility (% / yr)")
    ax.set_ylabel("expected return (% / yr)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("every point is a constrained argmin", fontsize=10, color="0.35")

    wlong = np.clip(np.asarray(long["w"]), 0.0, None)
    ax2.stackplot(pc * rts, wlong.T, colors=plt.cm.GnBu(np.linspace(0.35, 0.95, N)),
                  labels=[f"A{k}" for k in range(N)])
    ax2.set_xlim(pc * rts[0], pc * rts[-1])
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("target return (% / yr)")
    ax2.set_ylabel("long-only weights")
    # outside the axes: the dark swatches disappear against the dark blue area
    ax2.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("the mandate's transition map", fontsize=10, color="0.35")

    fig.suptitle('the efficient frontier as a family of argmins: '
                 '"port = @[w] w . (S w) st sum w = 1, w . mu = rt"',
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(here / "frontier.png")
    print(f"wrote {here / 'frontier.png'}")


if __name__ == "__main__":
    mu, S, rts = setup()
    free, long, tan = solve(mu, S, rts)
    check(free, long, tan, mu, S, rts)
    if "--no-plot" not in sys.argv:
        draw(free, long, tan, mu, S, rts)
