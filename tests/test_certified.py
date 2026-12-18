"""Witness.certified: the boolean, derived from the notes.

A research session found the notes trustworthy and the boolean not:
`converged` said True at answers the resolution notes flagged as wrong,
and the researcher ended up ignoring the flag.  `certified` is the
verdict the notes support -- converged AND free of every caveat that
says the number itself may be off."""
import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402


def test_a_clean_solve_is_certified():
    p = sel.Program("fit = @[x: R] (x - 2.0)^2\nfit via newton\n")
    w = p.run("fit")
    assert w.converged and w.caveats == [] and w.certified


def test_an_unresolved_basis_blocks_certification():
    # cheb(6) cannot represent cos(9 x) on [0, 6]: the trailing
    # coefficients stay large, the note says so, and certified follows
    # the note even where converged says True
    p = sel.Program(
        "fit = @[u: R -> R] int[x: 0.0..6.0] (u(x) - cos(9.0 * x))^2\n"
        "fit via newton disc u: cheb(6) quad 40\n")
    w = p.run("fit")
    assert any("unresolved basis" in c for c in w.caveats), (w.caveats, w.note)
    assert not w.certified
    assert "not resolved" in w.note        # the caveat's sentence is in the note


def test_a_stochastic_budget_is_never_certified():
    p = sel.Program("fit = @[x: R] (x - 2.0)^2\nfit via adam(0.1, 50)\n")
    w = p.run("fit")
    assert w.converged is None and not w.certified
