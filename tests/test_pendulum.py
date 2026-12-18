"""The pendulum example: the residual-minimising trajectory matches RK45,
including from near the inverted saddle."""
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from scipy.integrate import solve_ivp  # noqa: E402

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "pendulum"


def test_pendulum_matches_rk45_from_near_the_saddle():
    src = (EX / "pendulum.sel").read_text()
    w = sel.Program(src).edit(th0="th0 = 3.0").run("swing")
    assert w.objective < 1e-4 and w.violation < 1e-8
    u = w["th"]
    ref = solve_ivp(lambda t, y: [y[1], -0.25 * y[1] - np.sin(y[0])],
                    (0, 20.0), [3.0, 0.0], t_eval=np.linspace(0, 20, 41),
                    rtol=1e-10, atol=1e-10)
    got = np.array([float(u(t)) for t in ref.t])
    assert np.max(np.abs(got - ref.y[0])) < 1e-4
