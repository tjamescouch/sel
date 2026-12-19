"""SEL_F32=1: the contract is openly voided, not silently broken. The
witness stamps its precision, deterministic solvers are judged by float32
tolerances (so a good solution is not declared NOT-converged for missing a
float64 bar), and the curvature probe -- whose differencing floors mean
nothing in f32 -- stays quiet. The environment switch covers the process, so
everything here runs in a subprocess; one program's own `dtype` is in
test_precision.py."""
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402


def run_f32(code: str) -> str:
    out = subprocess.run([sys.executable, "-c", code],
                         env={**os.environ, "SEL_F32": "1"},
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


def test_deterministic_solver_converges_and_witness_says_f32():
    out = run_f32(
        "import numpy as np, sel\n"
        "rng = np.random.default_rng(3)\n"
        "X = rng.normal(size=(200, 8)).astype(np.float32)\n"
        "y = (X @ rng.normal(size=8)).astype(np.float32)\n"
        "w = sel.Program('fit = @ ||y - X ?w||^2 / 200', data=dict(X=X, y=y)).run('fit', via='lbfgs')\n"
        "print('converged', w.converged)\n"
        "print('dtype', w.dtype, '| curvature', w.curvature)\n"
        "print(repr(w))\n")
    assert "converged True" in out          # the f32 bar, not the unreachable f64 one
    assert "dtype float32 | curvature None" in out
    assert "[float32]" in out               # the voided contract is visible


def test_constraints_judged_by_f32_violation():
    out = run_f32(
        "import sel\n"
        "w = sel.Program('fit = @[x: R, y: R] (x - 2)^2 + (y - 1)^2 st x + y = 1').run('fit')\n"
        "print('ok', w.converged and w.violation < 1e-4, w.dtype)\n")
    assert "ok True float32" in out


def test_f64_default_is_untouched():
    w = sel.Program("fit = @[x: R] (x - 3)^2").run("fit")
    assert w.dtype == "float64"
    assert "[float" not in repr(w)          # no stamp noise in the default world
    assert w.curvature == "strict"          # the probe still runs in f64
    from sel.values import PRECISION
    assert PRECISION.name == "float64" and PRECISION.grad_tol == 1e-6


def test_a_program_can_ask_for_f64_in_an_f32_process():
    out = run_f32(
        "import sel\n"
        "w = sel.Program('fit = @[x: R] (x - 3)^2', config={'dtype': 'f64'}).run('fit')\n"
        "print(w.dtype, sel.Program('fit = @[x: R] (x - 3)^2').run('fit').dtype)\n")
    assert "float64 float32" in out


def test_quadratic_detection_stays_active_in_f32():
    # Reviewed 2026-12-16: the constant-Hessian probe compares two HVPs
    # against a 1e-9 relative bar, which looks too tight for float32 -- but
    # for quadratics written without cancellation (sums of squares and
    # products, like the least-squares forms SEL emits) the HVP tangent
    # computation never touches the primal point, so the two probes agree
    # bitwise in any precision and the bar is precision-independent. The
    # claim is about the form, not the mathematics: (w+1)**3 - w**3 is
    # mathematically quadratic yet its HVP goes through the cancelling
    # cubics, and is_quadratic rightly reports False for it in float32 --
    # the cost there is a missed newton route, never a wrong answer. This
    # pins the no-cancellation property (a probe rewritten via finite
    # differences would break it here first) and that a plain quadratic
    # still auto-routes to newton under SEL_F32=1.
    out = run_f32(
        "import numpy as np, jax.numpy as jnp\n"
        "from sel.solvers import is_quadratic\n"
        "rng = np.random.default_rng(1)\n"
        "W1 = jnp.asarray(rng.normal(size=(32, 16)))\n"
        "W2 = jnp.asarray(rng.normal(size=(24, 32)))\n"
        "b = jnp.asarray(rng.normal(size=24))\n"
        "F = lambda w: jnp.sum((W2 @ (W1 @ w) - b) ** 2)\n"
        "print('quad', is_quadratic(F, np.zeros(16)))\n"
        "import sel\n"
        "w = sel.Program('f = @[x: [3]] ||A x - y||^2',\n"
        "                data={'A': rng.normal(size=(5, 3)),\n"
        "                      'y': rng.normal(size=5)}).run('f')\n"
        "print('via', w.method)\n")
    assert "quad True" in out
    assert "newton" in out
