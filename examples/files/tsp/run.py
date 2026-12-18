"""The travelling salesman by annealed elastic net, measured honestly: against
brute force on ten 8-city instances (it finds some optima and misses others),
and against 2-opt local search on 40 cities.

    python examples/files/tsp/run.py            # about a minute; writes tsp.png
    python examples/files/tsp/run.py --no-plot
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N, SEED = 40, 3                    # the main instance
SMALL, SMALL_SEEDS = 8, range(10)  # the brute-forceable batch
K0, RATIO, STAGES = 0.2, 0.85, 25
A, B = 1.0, 2.0


def anneal(C, M, snapshots=()):
    """Shrink the temperature geometrically, warm-starting each solve from
    the last ring; the annealing loop is the outer algorithm, each stage one
    smooth selection."""
    n = len(C)
    th = 2 * np.pi * np.arange(M) / M
    y = C.mean(0) + 0.1 * np.stack([np.cos(th), np.sin(th)], 1)
    src = (here / "tsp.sel").read_text()
    base = sel.Program(src).edit(
        n=f"n = {n}", M=f"M = {M}",
        C=f"C = {np.asarray(C, dtype=float).tolist()}")
    kept, stalls = {}, 0
    for s, k in enumerate(K0 * RATIO ** np.arange(STAGES)):
        # the program carries the instance; each stage edits only the
        # temperature and warm-starts from the last ring
        w = base.edit(k=f"k = {float(k)!r}").run("net", start={"y": y})
        stalls += not w.converged      # a mid-anneal ftol stall is re-solved
        y = np.asarray(w["y"])         # by the next stage; the last must land
        if s in snapshots:
            kept[s] = y
    assert w.converged, "the final stage did not converge"
    if stalls:
        print(f"  ({stalls} of {STAGES} stages stopped on ftol before their "
              f"gradient test; each is re-solved by the next stage)")
    return y, kept


def solve():
    C = reference.make_cities(N, SEED)
    y, kept = anneal(C, int(2.5 * N), snapshots=(0, 7, 24))
    order, distinct = reference.read_tour(C, y)
    small = []
    for s in SMALL_SEEDS:
        Cs = reference.make_cities(SMALL, s)
        ys, _ = anneal(Cs, int(2.5 * SMALL))
        small.append((Cs, ys))
    return C, y, kept, order, distinct, small


def check(C, order, distinct, small):
    # the big tour is a real tour, and competitive with 2-opt
    assert distinct == N, f"only {distinct} of {N} cities got their own ring point"
    L = reference.tour_length(C, order)
    L2, o2 = reference.two_opt(C, restarts=20)
    ratio = L / L2
    print(f"n = {N}: net {L:.4f}, 2-opt best of 20 {L2:.4f}  (net / 2-opt = {ratio:.4f})")
    assert ratio < 1.01
    # the brute-forceable batch: exact where it is exact, honest where not
    gaps = []
    for Cs, ys in small:
        os_, ds = reference.read_tour(Cs, ys)
        assert ds == SMALL
        best, _ = reference.exact(Cs)
        gaps.append(reference.tour_length(Cs, os_) / best - 1)
    gaps = np.array(gaps)
    hits = int(np.sum(gaps < 1e-9))
    print(f"n = {SMALL}, {len(gaps)} instances vs brute force: "
          f"{hits} exact, mean gap {100 * gaps.mean():.1f}%, "
          f"worst {100 * gaps.max():.1f}%")
    assert hits >= 4 and gaps.mean() < 0.05 and gaps.max() < 0.25
    return L, L2, o2, gaps


def draw(C, kept, order, L, L2, small, gaps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.5), dpi=160, layout="constrained")
    fig.suptitle('the travelling salesman as an annealed soft selection:  '
                 '"net = @[y] b mean(seg) - a mean(att)"', fontsize=12)

    ks = sorted(kept)
    for s, alpha in zip(ks, (0.25, 0.5, 1.0)):
        y = np.vstack([kept[s], kept[s][:1]])
        ax[0].plot(y[:, 0], y[:, 1], "-", color="crimson", alpha=alpha, lw=1.4,
                   label=f"k = {K0 * RATIO ** s:.3f}")
    ax[0].plot(C[:, 0], C[:, 1], "ko", ms=4)
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set_title("the ring, as the temperature anneals")

    t = np.append(order, order[0])
    ax[1].plot(C[t, 0], C[t, 1], "-", color="crimson", lw=1.6)
    ax[1].plot(C[:, 0], C[:, 1], "ko", ms=4)
    ax[1].set_title(f"the tour it reads off: {L:.3f}\n(2-opt, best of 20 restarts: {L2:.3f})")

    worst = int(np.argmax(gaps))
    Cs, ys = small[worst]
    os_, _ = reference.read_tour(Cs, ys)
    best, ob = reference.exact(Cs)
    tb, tn = np.append(ob, ob[0]), np.append(os_, os_[0])
    ax[2].plot(Cs[tb, 0], Cs[tb, 1], "--", color="k", lw=1.4, label=f"exact {best:.3f}")
    ax[2].plot(Cs[tn, 0], Cs[tn, 1], "-", color="crimson", lw=1.8,
               label=f"net {reference.tour_length(Cs, os_):.3f}")
    ax[2].plot(Cs[:, 0], Cs[:, 1], "ko", ms=5)
    ax[2].legend(frameon=False, fontsize=9, loc="upper left")
    ax[2].set_title(f"honesty, n = {SMALL}: the relaxation can miss\n"
                    f"({100 * gaps.max():.0f}% long on its worst instance; "
                    f"{int(np.sum(gaps < 1e-9))} of {len(gaps)} exact)")

    for a in ax:
        a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    fig.savefig(here / "tsp.png")
    print("wrote tsp.png")


if __name__ == "__main__":
    C, y, kept, order, distinct, small = solve()
    L, L2, o2, gaps = check(C, order, distinct, small)
    if "--no-plot" not in sys.argv:
        draw(C, kept, order, L, L2, small, gaps)
