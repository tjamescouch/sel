"""Warm-starting module parameters by their qualified names: a solved
witness's values round-trip into a fresh Program, so training resumes
across processes (save the dict with np.savez, load it, pass it to start)."""
import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402
from sel.values import SelError  # noqa: E402

SRC = """
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
net = lin(3, 8) >> tanh >> lin(8, 1)
fit = @ E[(x, y) ~ D] (net(x)[0] - y)^2
fit via adam(0.02, 150) batch 16
"""


def program():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.3
    return sel.Program(SRC.replace("~ D]", "~ data(X, y)]"), data=dict(X=X, y=y))


def test_witness_params_resume_a_fresh_program():
    w1 = program().run("fit")
    params = {k: np.asarray(v) for k, v in w1.values.items() if "." in k}
    assert sorted(params) == ["lin0.W", "lin0.b", "lin1.W", "lin1.b"]

    # a fresh program, started from the saved parameters, continues the
    # descent; an identical fresh program without them starts from scratch
    resumed = program().run("fit", via="adam(0.02, 10) batch 16", start=params)
    cold = program().run("fit", via="adam(0.02, 10) batch 16")
    assert resumed.objective < 0.5 * cold.objective
    assert resumed.objective < 1.5 * w1.objective + 1e-9


def test_unknown_module_parameter_is_a_named_error():
    with pytest.raises(SelError, match="no module parameter 'lin0.Q'.*lin0.W"):
        program().run("fit", via="adam(0.02, 5) batch 16",
                      start={"lin0.Q": np.zeros((8, 3))})


def test_wrong_shape_is_a_named_error():
    with pytest.raises(SelError, match="start for 'lin0.W' has shape"):
        program().run("fit", via="adam(0.02, 5) batch 16",
                      start={"lin0.W": np.zeros((4, 4))})
