"""A long session must not run the process out of memory maps (Linux allows
65,530): before a top-level solve near that limit, sel drops JAX's compiled
code. The convection sweep that found this died at about 62,600."""
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel                                              # noqa: E402
from sel import _maps                                   # noqa: E402

SRC = """
c = {c}
fit = @[x: R, y: R] (x - c)^2 + (y + 2 c)^2 + x^2 y^2 / 10
fit via newton
"""


@pytest.fixture
def cleared(monkeypatch):
    calls = []
    monkeypatch.setattr(jax, "clear_caches", lambda: calls.append(1))
    monkeypatch.setattr(_maps, "relieved", 0)
    return calls


def _pretend(monkeypatch, have, most, platform="linux"):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(_maps, "count", lambda: have)
    monkeypatch.setattr(_maps, "limit", lambda: most)


def test_near_the_limit_the_caches_are_dropped(monkeypatch, cleared):
    _pretend(monkeypatch, 40000, 65530)
    assert _maps.relieve() and cleared == [1] and _maps.relieved == 1


def test_far_from_the_limit_nothing_happens(monkeypatch, cleared):
    _pretend(monkeypatch, 39000, 65530)                 # 0.6 of the limit is 39,318
    assert not _maps.relieve() and cleared == []


@pytest.mark.parametrize("have, most, platform", [(None, 65530, "linux"), (40000, None, "linux"),
                                                  (40000, 65530, "darwin")])
def test_where_the_limit_cannot_be_read_nothing_happens(monkeypatch, cleared, have, most, platform):
    _pretend(monkeypatch, have, most, platform)
    assert not _maps.relieve() and cleared == []


def test_every_top_level_solve_looks_and_the_answers_do_not_change(monkeypatch):
    want = [np.asarray(sel.Program(SRC.format(c=c)).run("fit")["x"]) for c in (1.0, 1.5, 2.0)]
    _pretend(monkeypatch, 60000, 65530)                 # always near: every solve drops the caches
    monkeypatch.setattr(_maps, "relieved", 0)
    got = [np.asarray(sel.Program(SRC.format(c=c)).run("fit")["x"]) for c in (1.0, 1.5, 2.0)]
    assert _maps.relieved == 3
    assert all(np.array_equal(g, w) for g, w in zip(got, want))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only Linux counts memory maps")
def test_on_linux_dropping_the_caches_gives_maps_back(monkeypatch):
    before = _maps.count()
    assert before and _maps.limit()
    for c in (1.0, 1.5, 2.0, 2.5):
        sel.Program(SRC.format(c=c)).run("fit")
    grown = _maps.count()
    assert grown > before, "each solve compiles, and compiled code is mapped"
    monkeypatch.setattr(_maps, "FRACTION", 0.0)
    assert _maps.relieve()
    assert _maps.count() < grown
