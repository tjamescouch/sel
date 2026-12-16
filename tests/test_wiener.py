"""The Wiener examples' checks, compact: the Kelly bet against Merton's
closed form, and the variance-optimal hedge against Black-Scholes price
and delta -- checked directly, because the kinked payoff makes the
witness's gradient test unreliable and the witness says so."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "wiener"
_spec = importlib.util.spec_from_file_location("wiener_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


def test_kelly_bet_is_mertons_fraction():
    T = 64
    w = sel.Program((here / "kelly.sel").read_text(),
                    data=dict(T=T, zs=np.zeros(T))).run("grow", start={"f": np.array(0.5)})
    assert w.converged
    f = float(np.asarray(w["f"]))
    assert abs(f - reference.merton()) / reference.merton() < 0.03


def test_hedge_rediscovers_black_scholes():
    T = 32
    w = sel.Program((here / "hedge.sel").read_text(),
                    data=dict(T=T, zs=np.zeros(T))).run(
        "hedge", via="lbfgs disc h: cheb(7, 7) samples 1024")
    # the witness refuses the kinked objective and says to check directly
    assert "not smooth" in w.note
    c = float(np.asarray(w["c"]))
    price, _ = reference.bs(1.0, 0.0)
    assert abs(c - price) < 4e-3
    h = w["h"]
    for t in (0.25, 0.5, 0.75):
        for S in (0.9, 1.0, 1.1):
            delta = reference.bs(S, t)[1]
            assert abs(float(h(t, (np.log(S) + 1) / 2)) - delta) < 0.08, (t, S)
