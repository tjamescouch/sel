"""The arbitrage example's claims, pinned: the best trade and the fair prices
meet, an independent linear program and exact round trips agree, and the
integer alarm never misses free money."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("scipy")

HERE = pathlib.Path(__file__).parent.parent / "examples" / "files" / "arbitrage"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def run():
    """run.py, whose plain `import reference` must find its own neighbour."""
    before = sys.modules.get("reference")
    sys.modules["reference"] = _load("arbitrage_reference", HERE / "reference.py")
    try:
        yield _load("arbitrage_run", HERE / "run.py")
    finally:
        sys.modules.pop("reference")
        if before is not None:
            sys.modules["reference"] = before


def test_the_shipped_table_is_the_one_marked_up_half_a_percent(run):
    import sel
    shipped = sel.Program(run.SRC).run("trade")
    trade, fair = run.solve(run.reference.quotes(0.005))
    assert float(shipped.objective) == float(trade.objective)


@pytest.mark.parametrize("edge, free", [(0.0, False), (0.0005, False),
                                        (0.0015, True), (0.005, True), (0.01, True)])
def test_trade_and_fair_prices_prove_each_other(run, edge, free):
    q = run.reference.quotes(edge)
    profit, out, loop = run.check(q, *run.solve(q))
    assert (profit > 1e-6) == free
    if free:
        assert [run.reference.NAMES[i] for i in loop] == ["USD", "EUR", "GBP"]


def test_the_integer_alarm_misses_nothing(run):
    _, fair = run.solve(run.reference.quotes(0.0))
    good = run.integer_prices(fair)
    real, missed, quiet, false = run.alarm_trial(good, trials=600)
    assert real > 50 and quiet > 50 and missed == 0
    # bad prices only cost false alarms: the guarantee is in the arithmetic
    bad = [int(p * k) + 1 for p, k in zip(good, (1.0, 1.01, 0.98, 1.02))]
    _, missed, _, false_bad = run.alarm_trial(bad, trials=600)
    assert missed == 0 and false_bad > false
    # and with prices that fit, a quiet table is silent
    assert run.reference.alarms(run.reference.ticks(run.reference.quotes(0.0)), good) == []
