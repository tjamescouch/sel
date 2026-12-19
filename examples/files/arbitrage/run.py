"""Mark one currency pair up by more and more, ask SEL for the best trade and
for the fair prices, and hold both to a linear program and to every round trip
multiplied out. Then test the hardware idea in the README: fair prices turned
into an integer alarm that never stays silent when there is free money.

    python examples/files/arbitrage/run.py          # about 20 s; writes arbitrage.png
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
SRC = (here / "arbitrage.sel").read_text()
EDGES = [0.0, 0.0005, 0.0015, 0.003, 0.005, 0.0075, 0.01]


def literal(q):
    return "[" + ", ".join("[" + ", ".join(repr(float(v)) for v in r) + "]" for r in q) + "]"


def solve(q):
    """(trade witness, fair witness) for one table of quotes."""
    p = sel.Program(SRC).edit(Q=f"Q = {literal(q)}")
    return p.run("trade"), p.run("fair")


def check(q, trade, fair):
    lp, (out, loop) = reference.best_profit(q), reference.best_loop(q)
    assert trade.certified and fair.certified        # constraints met to 1e-6
    got, bound = float(trade.objective), float(fair.objective)
    assert abs(got - bound) < 2e-7, (got, bound)     # each proves the other
    assert abs(got - lp) < 2e-7, (got, lp)
    assert (got > 1e-6) == (out > 1)                 # free money: a loop above 1
    return got, out, loop


# ------------------------------------------------------- the integer alarm

def integer_prices(fair, bits=24):
    """Fair dollar prices of one unit, scaled to integers. Any positive
    integers give a valid alarm; good ones give few false calls."""
    p = np.asarray(fair["p"]) * reference.WORTH
    return [int(round(v)) for v in p / p.max() * 2 ** bits]


def alarm_trial(price, trials=1500, seed=0):
    """Jitter the quiet quotes. Returns (free-money tables, of those missed,
    quiet tables, of those alarmed)."""
    rng = np.random.default_rng(seed)
    real = missed = quiet = false = 0
    for _ in range(trials):
        q = reference.quotes(0.0)
        q = q * (1 + rng.normal(0, 2.5e-4, q.shape) * (1 - np.eye(len(q))))
        q = np.array([[float(f"{v:.6g}") for v in r] for r in q])
        rang = bool(reference.alarms(reference.ticks(q), price))
        if reference.best_loop(q)[0] > 1:
            real, missed = real + 1, missed + (not rang)
        else:
            quiet, false = quiet + 1, false + rang
    return real, missed, quiet, false


# ------------------------------------------------------------------- draw

def draw(rows, shown):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=150)
    at = np.array([[-1, 0.8], [1, 0.8], [1, -0.8], [-1, -0.8]])
    x = np.asarray(shown["x"])
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            on = x[i, j] > 0.01
            ax.annotate("", at[j], at[i], zorder=2 if on else 1, arrowprops=dict(
                arrowstyle="-|>", shrinkA=24, shrinkB=24,
                connectionstyle="arc3,rad=0.13", lw=2.6 if on else 0.8,
                color="#d1495b" if on else "#c4c4c4"))
    for name, (a, b) in zip(reference.NAMES, at):
        ax.text(a, b, name, ha="center", va="center", fontsize=12,
                bbox=dict(boxstyle="circle,pad=0.5", fc="white", ec="black"))
    ax.set_xlim(-1.45, 1.45), ax.set_ylim(-1.25, 1.25), ax.axis("off")
    ax.set_title("EUR/GBP marked up 0.5%: the trades SEL makes", fontsize=10)

    fine = np.linspace(0, 0.0105, 85)
    bx.plot(100 * fine, [1e4 * reference.best_profit(reference.quotes(e)) for e in fine],
            color="#4878a8", label="linear program (scipy)")
    e = 100 * np.array([r[0] for r in rows])
    bx.plot(e, [1e4 * r[1] for r in rows], "o", ms=9, mfc="none", color="#d1495b",
            label="SEL: best trade")
    bx.plot(e, [1e4 * r[2] for r in rows], "x", color="black", label="SEL: fair-price bound")
    bx.axvspan(0, 0.1, color="#eeeeee")
    bx.text(0.05, 34, "costs eat it", rotation=90, ha="center", fontsize=9)
    bx.set_xlim(0, 1.05)
    bx.set_xlabel("how far EUR/GBP is marked up, %")
    bx.set_ylabel("profit, cents per $100 limit on each pair")
    bx.legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("The best trade and the fair prices agree, so each proves the other",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(here / "arbitrage.png")
    print(f"wrote {here / 'arbitrage.png'}")


def main():
    rows, shown, quiet_prices = [], None, None
    for e in EDGES:
        q = reference.quotes(e)
        trade, fair = solve(q)
        got, out, loop = check(q, trade, fair)
        rows.append((e, got, float(fair.objective)))
        path = "-".join(reference.NAMES[i] for i in loop + loop[:1])
        print(f"marked up {100 * e:.2f}%: profit {got:.6f}, bound {abs(rows[-1][2]):.6f}; "
              f"best loop {path} returns {float(out):.6f}")
        shown = trade if e == 0.005 else shown
        quiet_prices = integer_prices(fair) if e == 0 else quiet_prices
    assert [r[1] > 1e-6 for r in rows] == [e > 0.001 for e in EDGES]

    real, missed, quiet, false = alarm_trial(quiet_prices)
    print(f"integer alarm, prices {quiet_prices}: {real} tables held free money, "
          f"{missed} missed; {quiet} did not, {false} false alarms")
    assert missed == 0 and real > 100 and quiet > 100
    if "--no-plot" not in sys.argv:
        draw(rows, shown)


if __name__ == "__main__":
    main()
