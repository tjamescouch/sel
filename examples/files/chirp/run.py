"""Fit one mode, read in the residuals what it missed, fit two.

    python examples/files/chirp/run.py          # a few seconds; writes chirp.png
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
STARTS = {"one": [1, 0, 0.15, 2.5], "two": [1, 0, 0.15, 2.5, 0, 0.3, 0.15, 5.0]}


def setup():
    return sel.Program((here / "chirp.sel").read_text())


def solve(p):
    return {k: p.run(k) for k in STARTS}


def check(fits):
    """{fit: its residual}, each equal to scipy's."""
    left = {}
    for k, w in fits.items():
        assert w.certified, w
        (_, r), = w.problem.residuals()
        want, theirs = reference.fit(STARTS[k])
        got = np.array([float(w[n]) for n in "abdwpqez"[:len(want)]])
        assert np.allclose(got, want, atol=1e-6), (got, want)
        assert np.allclose(r, theirs, atol=1e-6)
        left[k] = r
    # what each residual still holds: the second mode, then only the ripple
    assert abs(reference.strongest(left["one"]) - 5.1) < 0.05
    assert abs(reference.strongest(left["two"]) - 17.0) < 0.05
    assert abs(np.sqrt(np.mean(left["two"] ** 2)) - 0.04 / np.sqrt(2)) < 2e-4
    return left


def draw(left):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, y = reference.T, reference.Y
    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(2, 2, figsize=(11.4, 6.2), dpi=150, sharex=True, sharey="row")
        for j, (k, name, c) in enumerate([("one", "One mode", "#ff8a3d"),
                                          ("two", "Two modes", "#4da3ff")]):
            r = left[k]
            ax[0, j].plot(t, y, "o", ms=3, color="#bbbbbb", label="signal")
            ax[0, j].plot(t, y - r, "-", lw=1.8, color=c, label="fit")
            ax[0, j].legend(frameon=False, loc="upper right")
            ax[0, j].set_title(f"{name}: RMS left over {np.sqrt(np.mean(r ** 2)):.4f}", fontsize=11)
            ax[1, j].axhline(0, color="white", lw=0.8)
            ax[1, j].plot(t, r, "-o", ms=3, lw=0.8, color=c)
            ax[1, j].set_title(f"what is left, strongest at {reference.strongest(r):.1f} rad/s",
                               fontsize=10)
            ax[1, j].set_xlabel("t")
        ax[0, 0].set_ylabel("y"), ax[1, 0].set_ylabel("y - fit")
        fig.tight_layout()
        fig.savefig(here / "chirp.png")
    print(f"wrote {here / 'chirp.png'}")


def main():
    left = check(solve(setup()))
    for k, r in left.items():
        print(f"{k}: RMS {np.sqrt(np.mean(r ** 2)):.4f} left over, "
              f"strongest at {reference.strongest(r):.2f} rad/s")
    if "--no-plot" not in sys.argv:
        draw(left)


if __name__ == "__main__":
    main()
