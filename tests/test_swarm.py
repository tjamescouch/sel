"""The swarm example: the SEL augmented-Lagrangian solve of the
collision-constrained trajectory problem agrees with scipy's SLSQP on the
same small instance (examples/files/swarm/reference.py), and the separation
constraint is active, not violated."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "swarm"

_spec = importlib.util.spec_from_file_location("swarm_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

N, T = 8, 24


def test_swarm_matches_slsqp():
    data, line, dmin, _, _ = reference.instance(N, T, 0.75 * np.pi, 0.46)
    p = sel.Program((EX / "swarm.sel").read_text(), data=data)
    w = p.run("traj", start={"p": line})
    assert w.converged
    path = np.asarray(w["p"])

    dmins = reference.pairwise_min(path)
    assert dmins.min() > dmin - 1e-6          # never closer than dmin
    assert abs(dmins.min() - dmin) < 1e-3     # and the constraint is active
    assert np.abs(path[0] - data["P0"]).max() < 1e-8
    assert np.abs(path[-1] - data["P1"]).max() < 1e-8

    res = reference.slsqp(data["P0"], data["P1"], line, dmin)
    assert res.success
    assert abs(w.objective - res.fun) < 1e-6 * (1 + res.fun)
