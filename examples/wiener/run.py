"""Two selections under a Wiener process -- about 20 s: Merton's bet sized
by maximising expected log wealth, and a call option hedged by minimising
the variance of the book over sampled paths. Check both against the closed
forms (reference.py): the Merton fraction, and Black-Scholes price and
delta, which the hedge rediscovers without being told. Draw the charts.

    python examples/wiener/run.py              # writes wiener.png
    python examples/wiener/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
TK, TH = 64, 32                           # steps: kelly, hedge
SIG_H = 0.2


# ---------------------------------------------------------------- solve

def solve():
    t0 = time.time()
    wk = sel.Program((here / "kelly.sel").read_text(),
                     data=dict(T=TK, zs=np.zeros(TK))).run("grow", start={"f": np.array(0.5)})
    print(wk)
    wh = sel.Program((here / "hedge.sel").read_text(),
                     data=dict(T=TH, zs=np.zeros(TH))).run("hedge")
    print(wh)
    print(f"[{time.time() - t0:.1f} s for both]")

    # the learned strategy as a plain vectorised function, via a dense grid
    from scipy.interpolate import RegularGridInterpolator
    h = wh["h"]
    tg = np.linspace(0.0, 1.0 - 1.0 / TH, TH)
    mg = np.linspace(0.02, 0.98, 60)
    vals = np.array([[float(h(t, m)) for m in mg] for t in tg])
    interp = RegularGridInterpolator((tg, mg), vals, bounds_error=False, fill_value=None)
    hedger = lambda t, S: interp(np.stack(np.broadcast_arrays(
        np.full_like(np.asarray(S, float), t), (np.log(S) + 1.0) / 2.0), axis=-1))
    return wk, wh, hedger


# ---------------------------------------------------------------- check

def check(wk, wh, hedger):
    # the bet: Merton's fraction, up to Monte Carlo and dt error
    f = float(np.asarray(wk["f"]))
    assert wk.converged
    assert abs(f - reference.merton()) / reference.merton() < 0.03, f

    # the premium: the Black-Scholes price (zero rate, zero drift)
    c = float(np.asarray(wh["c"]))
    price, _ = reference.bs(1.0, 0.0, sig=SIG_H)
    assert abs(c - price) < 2e-3, (c, price)

    # the strategy: Black-Scholes delta, learned from paths alone. The
    # witness refuses to certify this one -- the payoff has a kink, and it
    # says the gradient test is unreliable -- so the check is direct
    ts, Ss = np.array([0.25, 0.5, 0.75]), np.linspace(0.85, 1.2, 8)
    err = max(abs(float(hedger(t, np.array([S]))[0]) - reference.bs(S, t, sig=SIG_H)[1])
              for t in ts for S in Ss)
    assert err < 0.06, err

    # the book, out of sample: fresh numpy paths, hedging collapses the risk
    paths = reference.gbm_paths(20000, TH, sig=SIG_H)
    naked = reference.book(paths, lambda t, S: 0.0, c)
    hedged = reference.book(paths, hedger, c)
    assert hedged.std() < 0.25 * naked.std(), (hedged.std(), naked.std())

    print(f"f* {f:.4f} vs Merton {reference.merton():.4f}; premium {c:.5f} vs "
          f"Black-Scholes {price:.5f}; max delta error {err:.3f}; "
          f"out-of-sample risk {naked.std():.4f} naked -> {hedged.std():.4f} hedged")
    return paths, naked, hedged


# ---------------------------------------------------------------- draw

def draw(wk, wh, hedger, paths, naked, hedged):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=160)

    ax = axes[0, 0]                                     # the market
    ts = np.linspace(0, 1, TH + 1)
    for p in paths[:60]:
        ax.plot(ts, p, color="#2a6f97", alpha=0.07, lw=0.8)
    oc = reference.candles(paths[2], 16)
    cw = 1.0 / 16
    for k, (o, hi, lo, cl) in enumerate(oc):
        x = (k + 0.5) * cw
        up = cl >= o
        col = "#2e7d32" if up else "#c62828"
        ax.plot([x, x], [lo, hi], color=col, lw=1.0)
        ax.add_patch(plt.Rectangle((x - 0.3 * cw, min(o, cl)), 0.6 * cw,
                                   abs(cl - o) + 1e-4, color=col))
    ax.axhline(1.0, color="0.8", lw=0.8, ls=":")
    ax.set_xlabel("t")
    ax.set_ylabel("price")
    ax.set_title("the Wiener process the selections live on", fontsize=10, color="0.35")

    ax = axes[0, 1]                                     # the strategy
    Ss = np.linspace(0.78, 1.28, 120)
    for t, col in zip((0.25, 0.5, 0.75), ("#9bc1d4", "#4a8bab", "#1d3557")):
        ax.plot(Ss, [reference.bs(S, t, sig=SIG_H)[1] for S in Ss], color="0.6", lw=3.0)
        ax.plot(Ss[::6], hedger(t, Ss[::6]), "o", color=col, ms=4, label=f"t = {t}")
    ax.plot([], [], color="0.6", lw=3.0, label="Black-Scholes delta")
    ax.axvline(1.0, color="0.85", lw=0.8, ls=":")
    ax.set_xlabel("spot")
    ax.set_ylabel("units held")
    ax.set_title("the learned hedge is the delta no one wrote down", fontsize=10, color="0.35")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]                                     # the book
    bins = np.linspace(-0.35, 0.2, 80)
    ax.hist(naked, bins=bins, color="#c17767", alpha=0.75, label=f"naked  (std {naked.std():.3f})")
    ax.hist(hedged, bins=bins, color="#2a6f97", alpha=0.85, label=f"hedged (std {hedged.std():.3f})")
    ax.axvline(0.0, color="0.4", lw=0.8)
    ax.set_xlabel("P&L at expiry (fresh paths, premium collected)")
    ax.set_title("sell the option, trade the argmin: the risk collapses", fontsize=10, color="0.35")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1, 1]                                     # the bet
    fs = np.linspace(-0.3, 2.2, 120)
    ax.plot(fs, reference.log_growth(fs, 4000, TK), color="0.6", lw=2.5,
            label="E[log wealth], fresh simulation")
    f = float(np.asarray(wk["f"]))
    ax.axvline(reference.merton(), color="0.45", lw=1.0, ls="--",
               label=f"Merton (mu-rf)/sig^2 = {reference.merton():.3f}")
    ax.plot(f, float(wk.objective), "*", color="#1d3557", ms=15,
            label=f"sel argmax f* = {f:.3f}")
    ax.set_xlabel("fraction of wealth at risk")
    ax.set_ylabel("expected log growth")
    ax.set_title("how much to bet: the Kelly point", fontsize=10, color="0.35")
    ax.legend(frameon=False, fontsize=8, loc="lower center")

    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("stochastic calculus as selection: a bet sized and an option hedged "
                 "over the same kind of noise", fontsize=12)
    fig.tight_layout()
    fig.savefig(here / "wiener.png")
    print(f"wrote {here / 'wiener.png'}")


if __name__ == "__main__":
    wk, wh, hedger = solve()
    paths, naked, hedged = check(wk, wh, hedger)
    if "--no-plot" not in sys.argv:
        draw(wk, wh, hedger, paths, naked, hedged)
