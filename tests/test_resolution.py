"""The float64-resolution certificate (outside review, 2026-12-18).

A warm start that lands within float noise of a minimum can sit with a
gradient a few percent above grad_tol forever: L-BFGS-B exits on its
ftol immediately (the objective cannot decrease by more than its own
evaluation noise), so no retry or re-press ever moves it, and the flag
stays red at the right answer -- sellab's BEC hero press did exactly
this on a reviewer's machine (gradient 3.63e-6 against a bar of
3.59e-6, 0 iterations, five presses, no verdict).

The certificate is not a looser bar. It demands the gradient within the
LOOSE tolerance (the bar stochastic witnesses are already judged by)
AND that no descent along -g is resolvable in the objective's own
float64 precision. The cancellation objective ((c + q) - c) makes the
regime deterministic: its evaluated value carries absolute noise ~ c *
eps while autodiff's gradient is exact, so the solver is noise-blind
exactly the way the warm BEC press is.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program  # noqa: E402
from sel.solvers import methods  # noqa: E402


def run(src, name="press", **kw):
    return Program(src, **kw).run(name)


def _noisy_vg(noise_amp):
    """A value-and-gradient pair in the warm-BEC regime: the VALUE carries
    deterministic evaluation noise (as a big quadrature sum does), while
    the GRADIENT is exact (as autodiff's is). XLA folds away synthetic
    cancellation like (c + q) - c, so the noise is injected here, at the
    solver interface, which is where real evaluation noise lives."""
    import jax.numpy as jnp

    def vg(z, *params):
        x = float(np.asarray(z).ravel()[0])
        v = (x - 1.0) ** 2 + noise_amp * np.sin(1e8 * x)
        return jnp.asarray(v), jnp.asarray([2.0 * (x - 1.0)])
    return vg


def test_noise_floor_minimum_certifies_at_resolution():
    # the start is 1.9e-6 from the true minimum: the exact gradient
    # 3.8e-6 sits just above grad_tol * (1 + |f|) ~ 1e-6 (the warm-BEC
    # press), while the resolvable descent (1.9e-6)^2 ~ 3.6e-12 drowns
    # in 2e-6 of evaluation noise -- the solver cannot move, and the
    # certificate must recognise the point as stationary at the
    # objective's own resolution
    x, info = methods.lbfgs(None, np.array([1.0000019]),
                            compiled=_noisy_vg(2e-6))
    assert info["converged"] is True
    assert info.get("resolution") is not None
    np.testing.assert_allclose(float(np.asarray(x)[0]), 1.0, atol=1e-5)


def test_a_genuinely_unconverged_point_is_still_refused():
    # same noise, but the start is 1e-3 away: the gradient 2e-3 fails
    # even the loose bar, so the certificate must not fire
    x, info = methods.lbfgs(None, np.array([1.001]),
                            compiled=_noisy_vg(2e-6), maxiter=0)
    assert info["converged"] is False
    assert info.get("resolution") is None


def test_a_stalled_point_with_resolvable_descent_is_refused():
    # the gradient 5e-5 passes the loose gate, but the objective is
    # CLEAN: descent along -g is plainly resolvable, so the proportional
    # probe must find it and refuse the certificate (the probe is pinned
    # directly -- scipy would simply solve this clean quadratic)
    import jax.numpy as jnp
    vg = _noisy_vg(0.0)
    x0 = np.array([1.000025])
    F = lambda z: vg(z)[0]
    g = np.asarray(vg(jnp.asarray(x0))[1])
    assert methods.resolution_certified(
        F, x0, g, float(F(jnp.asarray(x0))), float(np.linalg.norm(g))) is False


def test_clean_minima_still_converge_without_the_certificate():
    # the ordinary path is untouched: a clean quadratic certifies by the
    # standard gradient test, and the resolution note never appears
    w = run("press = @[x: R] (x - 2)^2\npress via lbfgs")
    assert w.converged is True
    assert "float64 resolution" not in w.note
    np.testing.assert_allclose(float(w["x"]), 2.0, atol=1e-8)


def test_a_narrow_curved_valley_stall_is_refused():
    # review F110: on the floor of a narrow curved valley no step straight
    # along -g descends -- the steep walls dominate every scale -- so the
    # old certificate called the stall stationary far from the minimum
    # (objective 0.3 at x = 8.2 where the minimum is 0 at x = 10). The
    # curvature-corrected noise measurement and the Newton-direction probe
    # must both refuse it; these are multi-dimensional, so they cannot be
    # covered by the one-variable tests above
    w = run("press = @[x: R, y: R] 100.0*(y - exp(x))^2 + 0.1*(x - 10.0)^2\n"
            "press via lbfgs")
    assert (not w.converged) or float(w.objective) < 1e-3


def test_a_cubic_valley_stall_is_refused():
    # review F110, second case: the same geometry with a cubic floor; the
    # stall at x ~ 41 (objective ~ 35, minimum 0 at x = 100) was certified
    # because the stiff wall inflated the measured noise until nothing was
    # resolvable. The Newton probe descends along the floor and refuses it
    w = run("press = @[x: R, y: R] 10.0*(y - x^3)^2 + 0.01*(x - 100.0)^2\n"
            "press via lbfgs")
    assert (not w.converged) or float(w.objective) < 1e-3


def test_slowly_unbounded_constrained_objectives_are_refused():
    # review F114: an objective that falls slowly forever has a tiny
    # ABSOLUTE gradient far out, so it slipped past the runaway test; the
    # 10x-stretch probe sees it still falling and refuses, with both
    # methods and for both shapes of slow fall
    for body, method in [
        ("0.0 - log(1.0 + x[0]^2) + (x[1]-1.0)^2", "lbfgs"),
        ("0.0 - log(1.0 + x[0]^2) + (x[1]-1.0)^2", "newton"),
        ("0.0 - 0.0000001*x[0] + (x[1]-1.0)^2", "lbfgs"),
    ]:
        w = run(f"press = @[x:[2]] {body} st x[1] = 1.0\n"
                f"press via {method} start x: [1.0,0.5]")
        assert w.converged is False, (body, method)
        assert "unbounded" in w.note or "ran away" in w.note, (body, method)


def test_a_genuinely_large_answer_still_converges():
    # the F82 guarantee stands beside F114: a solved minimum at x = 2e6
    # does not improve when stretched, so the probe leaves it alone
    w = run("press = @[x:[2]] (x[0]-2000000.0)^2 + (x[1]-1.0)^2 st x[0] >= 0.0\n"
            "press via newton")
    assert w.converged is True
    np.testing.assert_allclose(float(w.objective), 0.0, atol=1e-6)


def test_a_padded_valley_stall_is_refused_above_the_dense_probe_size():
    # review F110, third round: padding the valley with 64 clean
    # coordinates pushed the problem past the dense-Hessian probe's size
    # cap and the stall certified again. The Newton direction now comes
    # from conjugate gradients on Hessian-vector products above that
    # size, so the probe runs at every n
    w = run("press = @[x: R, y: R, z: [64]] 100.0*(y - exp(x))^2 "
            "+ 0.1*(x - 10.0)^2 + sum((z-1.0)^2)\npress via lbfgs")
    assert (not w.converged) or float(w.objective) < 1e-3
    # a clean large quadratic still certifies through the same probe
    w2 = run("press = @[z: [128]] sum((z-1.0)^2)\npress via lbfgs")
    assert w2.converged is True
    np.testing.assert_allclose(float(w2.objective), 0.0, atol=1e-8)


def test_a_constraint_tying_growing_coordinates_does_not_hide_a_runaway():
    # review F114, second round: x[1] - x[0] = 1.0 broke under the 10x
    # coordinate stretch, switching the probe off. Extending the whole
    # travel from the start keeps every affine constraint satisfied
    w = run("press = @[x:[2]] 0.0 - log(1.0 + x[0]^2) st x[1] - x[0] = 1.0\n"
            "press via lbfgs start x: [1.0,2.0]")
    assert w.converged is False
    assert "unbounded" in w.note or "ran away" in w.note
    # a large answer reached by long travel is still a finished solve
    w2 = run("press = @[x:[2]] (x[0]-3000000.0)^2 + (x[1]-1.0)^2 "
             "st x[1] = 1.0\npress via newton start x: [1.0,1.0]")
    assert w2.converged is True


def test_the_travel_probe_survives_starts_off_the_constraint():
    # review F114, third round: the whole-travel probe keeps an affine
    # constraint only when the START satisfied it, and an inequality
    # that becomes active bends the feasible set off the travel line.
    # The projected-travel probe removes the part of the travel that
    # changes the active constraints and probes from the final point.
    for via in ("lbfgs", "newton"):
        w = run("press = @[x:[2]] 0.0 - log(1.0 + x[0]^2) "
                "st x[1] - x[0] = 1.0\n"
                f"press via {via} start x: [1.0,1.0]")
        assert w.converged is False, via
    # the same tie written as two inequalities, from a feasible start
    w = run("press = @[x:[2]] 0.0 - log(1.0 + x[0]^2) "
            "st x[1] - x[0] <= 1.0, x[0] - x[1] <= 1.0\n"
            "press via lbfgs start x: [1.0,1.0]")
    assert w.converged is False
    # and with no start at all (the default start is off the constraint)
    w = run("press = @[x:[2]] 0.0 - log(1.0 + x[0]^2) "
            "st x[1] - x[0] = 1.0\npress via lbfgs")
    assert w.converged is False
