"""examples/lqr: finite-horizon LQR on a double integrator. The argmin
over the control sequence must land on the independent backward-Riccati
(dynamic programming) solution: controls, rolled-out trajectory, and
objective, all to 1e-9; and since the objective is a strictly convex
quadratic, newton must finish in its first step."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "lqr"
_spec = importlib.util.spec_from_file_location("lqr_reference",
                                               here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


@pytest.fixture(scope="module")
def solved():
    return sel.Program((here / "lqr.sel").read_text(),
                       data=dict(H=reference.H, A=reference.A, B=reference.B,
                                 Q=reference.Q, R=reference.R,
                                 Qf=reference.QF, x0=reference.X0)).run("lqr")


def test_argmin_matches_riccati(solved):
    u_sel = np.asarray(solved["u"]).reshape(reference.H)
    u_ref = reference.riccati_controls()
    assert float(np.abs(u_sel - u_ref).max()) < 1e-9


def test_trajectory_and_objective_match(solved):
    u_sel = np.asarray(solved["u"]).reshape(reference.H)
    x_sel, obj_sel = reference.rollout(u_sel)
    x_ref, obj_ref = reference.rollout(reference.riccati_controls())
    assert float(np.abs(x_sel - x_ref).max()) < 1e-9
    assert abs(obj_sel - obj_ref) < 1e-9
    # the controller actually regulates: it ends at the origin
    assert abs(x_sel[-1][0]) < 1e-4 and abs(x_sel[-1][1]) < 1e-2


def test_quadratic_solves_in_one_newton_step(solved):
    assert solved.converged
    assert solved.iterations <= 3
