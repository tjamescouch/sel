"""SEL_F32=1: the contract is openly voided, not silently broken. The
witness stamps its precision, deterministic solvers are judged by float32
tolerances (so a good solution is not declared NOT-converged for missing a
float64 bar), and the curvature probe -- whose differencing floors mean
nothing in f32 -- stays quiet. Everything f32 runs in a subprocess, because
JAX's x64 flag is process-global."""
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


def test_sidecar_dtype_points_at_the_env_switch():
    from sel.values import SelError
    with pytest.raises(SelError, match="SEL_F32=1"):
        sel.Program("fit = @[x: R] x^2", config={"dtype": "f32"})
