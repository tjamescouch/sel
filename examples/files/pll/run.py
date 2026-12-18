"""A phase-locked loop, twice over: tune the loop gains by
differentiating through the whole loop (pll.sel), then replace the
textbook sin detector with four free harmonics and let the calculus
choose them (detector.sel). The found detector is compared with -p'/p,
the locally optimal detector for the noise density -- a formula the
program is never given."""
import importlib.util
import pathlib
import sys

import numpy as np

import sel

here = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pll_reference", here / "reference.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules["pll_reference"] = ref
_spec.loader.exec_module(ref)

T, M = ref.T, ref.M


# ------------------------------------------------- experiment 1: tuning
def press(p, name, unknowns):
    """Solve, and if the verdict is borderline on this machine's BLAS,
    press again from the solve's own iterate (a warm restart changes no
    check -- the converged assertions below stand)."""
    w = p.run(name)
    for _ in range(2):
        if w.converged:
            break
        w = p.run(name, start={u: np.asarray(w[u]) for u in unknowns})
    return w


def tune(noise):
    nz = np.random.default_rng(0).normal(size=401) * noise
    p = sel.load(str(here / "pll.sel"),
                 data={"nz": nz, "k0": np.array([0.2, 0.01])})
    w = press(p, "tune", ["k"])
    assert w.converged
    k = np.asarray(p.eval("k"), dtype=float)
    # the independent check: plain numpy re-runs the tuned loop (F56)
    assert abs(ref.pll_objective(k, nz) - float(w.objective)) < 1e-9
    return k, float(w.objective)


# ------------------------------------------------- experiment 2: search
def search(noise):
    theta, y = ref.signals(noise, seed=1)
    p = sel.load(str(here / "detector.sel"), data={"theta": theta, "y": y})
    wa, wb = press(p, "base", ["a"]), press(p, "best", ["b"])
    assert wa.converged and wb.converged
    a = np.asarray(p.eval("a"), dtype=float)
    b = np.asarray(p.eval("b"), dtype=float)
    # the independent check: the numpy loop re-measures sel's objectives,
    # the found detector's AND the sin baseline's (F56)
    assert abs(ref.simulate(b[:4], b[4], theta, y) - float(wb.objective)) < 1e-9
    assert abs(ref.simulate([a[0]], a[1], theta, y) - float(wa.objective)) < 1e-9
    held = [ref.signals(noise, seed) for seed in range(100, 130)]
    e_sin = float(np.mean([ref.simulate([a[0]], a[1], *d) for d in held]))
    e_new = float(np.mean([ref.simulate(b[:4], b[4], *d) for d in held]))
    return a, b, e_sin, e_new, theta, y


def solve():
    out = {"tune": {n: tune(n) for n in (0.05, 0.2, 0.5)},
           "search": {n: search(n) for n in (0.2, 0.6, 1.0)}}
    return out


def check(r):
    # experiment 1: more noise, lower gains -- a narrower, slower loop
    gains = {n: k for n, (k, _) in r["tune"].items()}
    assert gains[0.05][0] > gains[0.2][0] > gains[0.5][0]
    assert gains[0.05][1] > gains[0.2][1] > gains[0.5][1]
    # the pinned transcript (same seed, same program; last digits float)
    assert np.allclose(gains[0.2], [0.2296, 0.0152], atol=2e-3)
    assert abs(r["tune"][0.2][1] - 0.01120) < 2e-4

    # experiment 2: held out, the found detector never loses, and wins
    # where the noise wraps (that is where sin stops being the score)
    for n, (a, b, e_sin, e_new, _, _) in r["search"].items():
        assert e_new <= e_sin * 1.005, (n, e_sin, e_new)
    assert 1 - r["search"][0.6][3] / r["search"][0.6][2] > 0.010
    assert 1 - r["search"][1.0][3] / r["search"][1.0][2] > 0.040

    # the found detector tracks -p'/p where the data constrains it
    for n in (0.6, 1.0):
        a, b, _, _, theta, y = r["search"][n]
        x, p, score = ref.theory(n)
        found = sum(b[i] * np.sin((i + 1) * x) for i in range(4))
        wrapped = (y - theta + np.pi) % (2 * np.pi) - np.pi
        seen = np.abs(x) <= np.quantile(np.abs(wrapped), 0.995)
        fu, su = ref.unit(found, p)[seen], ref.unit(score, p)[seen]
        c = float(np.corrcoef(fu, su)[0, 1])
        # sin itself scores 0.989 at noise 0.6 by the same formula, so a
        # bare level cannot separate the found detector from the textbook
        # one: require it to correlate BETTER than sin as well (F56)
        c_sin = float(np.corrcoef(ref.unit(np.sin(x), p)[seen], su)[0, 1])
        assert c > 0.98 and c > c_sin, (n, c, c_sin)
    print("all checks pass")


def draw(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for noise, ax in zip((0.2, 0.6, 1.0), axes):
        a, b, e_sin, e_new, theta, y = r["search"][noise]
        x, p, score = ref.theory(noise)
        found = sum(b[i] * np.sin((i + 1) * x) for i in range(4))
        wrapped = (y - theta + np.pi) % (2 * np.pi) - np.pi
        seen = np.abs(x) <= np.quantile(np.abs(wrapped), 0.995)
        ax.plot(x, ref.unit(np.sin(x), p), color="#999", label="sin (textbook)")
        ax.plot(x, ref.unit(score, p), "--", color="#d9822b", label="theory: $-p'/p$")
        ax.plot(x[seen], ref.unit(found, p)[seen], color="#2563a8", lw=2.2,
                label="found by sel")
        ax.set_title(f"noise {noise} rad: held-out {100 * (1 - e_new / e_sin):+.1f}% vs sin",
                     fontsize=10)
        ax.set(xlabel="phase error (rad)", ylim=(-4, 4))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("detector output (scaled)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(here / "pll.png", dpi=150)
    print(f"wrote {here / 'pll.png'}")


if __name__ == "__main__":
    r = solve()
    for n, (k, obj) in r["tune"].items():
        print(f"tune, noise {n}: kp {k[0]:.4f}  ki {k[1]:.4f}  obj {obj:.5f}")
    for n, (a, b, e_sin, e_new, _, _) in r["search"].items():
        print(f"search, noise {n}: held-out sin {e_sin:.5f} found {e_new:.5f} "
              f"({100 * (1 - e_new / e_sin):+.2f}%)")
    check(r)
    draw(r)
