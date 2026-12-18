"""The three-body figure-eight as one selection: n equal bodies chase
each other around a single closed curve, and minimising the action of
the least-action principle over the curve's Fourier coefficients finds
the choreography. Nothing in the program names an orbit.

The checks are independent of sel (reference.py): Newton's equations are
integrated from the solved state with RK4 and the bodies must stay on
the curve; the action is re-measured by trapezoid; the shape is
classified (the eight crosses its own origin, the circle never does).
The solve climbs a spectral ladder (K = 8 -> 16 -> 32 harmonics, each
warm-starting the next), and the Newton deviation falls with it:
about 3e-1, 4e-3, 2e-6.

    python examples/files/choreo/run.py              # writes choreo.png
    python examples/files/choreo/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N = 3
LADDER = [(8, 96), (16, 256), (32, 512)]       # (harmonics, time samples)
SOFT = 1e-12


def setup():
    """The Lissajous seed of the eight: x = cos t, y ~ sin 2t. The even/odd
    basis (x cosines, y sines) quotients out rotation, translation and
    time-slide; the seed picks the eight's valley rather than the circle's."""
    K0 = LADDER[0][0]
    A = np.zeros(K0)
    B = np.zeros(K0)
    A[0], B[1] = 1.2, 0.55
    return A, B


def solve(A, B):
    src = (here / "choreo.sel").read_text()
    w = None
    for K, M in LADDER:
        p = sel.Program(src).edit(K=f"K    = {K}", M=f"M    = {M}")
        A0, B0 = np.zeros(K), np.zeros(K)
        A0[: len(A)], B0[: len(B)] = A, B
        t0 = time.time()
        w = p.run("orbit", start={"A": A0, "B": B0})
        A, B = np.asarray(w.values["A"]), np.asarray(w.values["B"])
        print(f"  K={K:2d} M={M}: action {float(w.objective):.8f}, "
              f"{'converged' if w.converged else 'NOT CONVERGED'} "
              f"({time.time() - t0:.1f} s)")
    return w, A, B


def check(w, A, B):
    assert w.converged, "the final rung did not converge"
    dev = reference.newton_deviation(A, B, N, steps=40000)
    print(f"  newton deviation over one period: {dev:.2e}")
    assert dev < 1e-5, f"integrated bodies leave the curve: {dev:.2e}"
    act = reference.action(A, B, N, M=LADDER[-1][1], soft=SOFT)
    gap = abs(act - float(w.objective))
    print(f"  action, re-measured by trapezoid: {act:.8f} (gap {gap:.1e})")
    assert gap < 1e-6, f"action disagrees with the witness: {gap:.1e}"
    rmin, rmax = reference.shape(A, B)
    print(f"  shape: r in [{rmin:.5f}, {rmax:.5f}]")
    assert rmin < 0.01 * rmax, "no origin crossing: this is not the eight"
    assert rmax - rmin > 0.5 * rmax, "nearly constant radius: the circle"


def draw(A, B, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = np.linspace(0, 2 * np.pi, 2000)
    x, y, _, _ = reference.curve(A, B, ts)
    q, v = reference.bodies_at(A, B, 0.0, N)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, y, lw=1.6, color="#30507a")
    ax.scatter(q[:, 0], q[:, 1], s=90, zorder=3,
               color=["#c0392b", "#27ae60", "#8e44ad"])
    for i in range(N):
        ax.annotate("", xy=q[i] + 0.22 * v[i] / np.hypot(*v[i]), xytext=q[i],
                    arrowprops=dict(arrowstyle="->", lw=1.4, color="0.35"))
    dev = reference.newton_deviation(A, B, N)
    ax.set_title("three bodies, one curve: the figure-eight, seed-selected\n"
                 f"action {reference.action(A, B, N):.6f}; Newton deviation "
                 f"over one period {dev:.1e}", fontsize=10)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    print(f"  wrote {path}")


def main():
    print("solve: the spectral ladder")
    A, B = setup()
    w, A, B = solve(A, B)
    print("check: Newton, the action, the shape")
    check(w, A, B)
    if "--no-plot" not in sys.argv:
        draw(A, B, here / "choreo.png")


if __name__ == "__main__":
    main()
