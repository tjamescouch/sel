"""The frontier example's checks, compact: each mandate against its closed
form (KKT, two-fund quadratic, S^-1 (mu - rf)) and against scipy; and the
solver behaviours it leans on -- bounds through the augmented Lagrangian,
witness convergence judged at active bounds."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "frontier"
_spec = importlib.util.spec_from_file_location("frontier_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402

RTS = [0.02, 0.06, 0.10]


@pytest.fixture(scope="module")
def market():
    mu, S, _ = reference.instance()
    return mu, S


def program(mu, S, rt):
    return sel.Program((here / "frontier.sel").read_text(),
                       data=dict(N=8, mu=mu, S=S, rt=rt, rf=0.02))


def test_minvar_solves_the_kkt_system(market):
    mu, S = market
    p = program(mu, S, RTS[0])
    sw = p.sweep("port", rt=RTS)
    for k, rt in enumerate(RTS):
        w = sw.witnesses[k]
        assert w.converged and w.violation < 1e-6
        assert np.abs(np.asarray(w["w"]) - reference.minvar(mu, S, rt)).max() < 1e-6
    # the two-fund theorem: variance is an exact quadratic in the target
    dv = np.abs(np.asarray(sw.objective) - reference.frontier_variance(mu, S, np.array(RTS)))
    assert dv.max() < 1e-8


def test_long_only_bound_is_enforced_and_certified(market):
    mu, S = market
    w = program(mu, S, RTS[1]).run("long")
    ws = np.asarray(w["w"])
    assert w.converged and w.violation < 1e-6     # projected-gradient verdict
    assert ws.min() >= 0.0                        # the bound, exactly
    assert np.abs(ws - reference.long_only(mu, S, RTS[1])).max() < 1e-5
    assert w.objective >= program(mu, S, RTS[1]).run("port").objective - 1e-10


def test_tangency_is_the_closed_form(market):
    mu, S = market
    w = program(mu, S, RTS[0]).run("sharpe", start={"w": np.full(8, 1 / 8)})
    assert w.converged
    assert np.abs(np.asarray(w["w"]) - reference.tangency(mu, S, 0.02)).max() < 1e-6
