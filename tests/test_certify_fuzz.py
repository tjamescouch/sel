"""Certified answers have no lower feasible point next to them.

tests/certfuzz.py generates problems in the shapes that have broken
certification (inflections, bounds without multipliers, objectives in small
units, unit changes, never-active constraints) and checks each certified answer
with an oracle that shares no code with sel's solvers.

The quick tier runs in CI. SEL_FUZZ=N runs N more seeds per family.
"""
import os

import pytest

import certfuzz

# found by the fuzzer on 2026-12-20, each a wrong certificate before the probe
KNOWN = [(100, "poly1"), (112, "poly1"), (125, "poly1"), (157, "poly1"),
         (112, "pad"), (157, "pad"), (195, "pad"),
         (102, "scaled"), (104, "scaled"), (107, "scaled"), (112, "scaled"),
         (113, "scaled"), (114, "scaled"), (124, "scaled"), (128, "scaled"),
         (152, "scaled"), (156, "scaled"), (165, "scaled"), (177, "scaled"),
         (184, "scaled"), (195, "scaled"), (199, "scaled")]
# wrong for longer: a minimum 5e-10 deep beside a near-inflection, 1e-2 from a
# point 2e-7 lower, and two in small units
KNOWN += [(158, "poly1"), (180, "scaled"), (317, "scaled")]

QUICK = [(s, f) for s in range(0, 8) for f in certfuzz.FAMILIES]
LONG = [(s, f) for s in range(1000, 1000 + int(os.environ.get("SEL_FUZZ", "0")))
        for f in certfuzz.FAMILIES]


def check(seed, family):
    r = certfuzz.run(seed, family)
    assert not r["status"].startswith("WRONG"), r


@pytest.mark.parametrize("seed, family", KNOWN + QUICK)
def test_certified_means_no_lower_point_nearby(seed, family):
    check(seed, family)


@pytest.mark.slow
@pytest.mark.parametrize("seed, family", LONG)
def test_long_fuzz(seed, family):
    check(seed, family)
