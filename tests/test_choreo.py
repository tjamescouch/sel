"""The choreography example: the figure-eight is found by the ladder's
middle rung, Newton agrees, and the independent action agrees."""
import importlib.util
import pathlib

import numpy as np

import sel

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "choreo"
# By path and under its own name: a plain `import reference` takes whichever
# example's reference.py another test file loaded first.
_spec = importlib.util.spec_from_file_location("choreo_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


def test_figure_eight_is_the_argmin():
    src = (here / "choreo.sel").read_text()
    A = np.zeros(8)
    B = np.zeros(8)
    A[0], B[1] = 1.2, 0.55
    w = None
    for K, M in [(8, 96), (16, 256)]:
        p = sel.Program(src).edit(K=f"K    = {K}", M=f"M    = {M}")
        A0, B0 = np.zeros(K), np.zeros(K)
        A0[: len(A)], B0[: len(B)] = A, B
        w = p.run("orbit", start={"A": A0, "B": B0})
        A, B = np.asarray(w.values["A"]), np.asarray(w.values["B"])
    assert w.converged
    # Newton's equations, integrated without sel, keep the bodies on the curve
    assert reference.newton_deviation(A, B, 3, steps=20000) < 5e-3
    # the action, re-measured by trapezoid, agrees with the witness
    assert abs(reference.action(A, B, 3, M=256, soft=1e-12) - float(w.objective)) < 1e-6
    # the shape is the eight, not the circle
    rmin, rmax = reference.shape(A, B)
    assert rmin < 0.01 * rmax and rmax - rmin > 0.5 * rmax
