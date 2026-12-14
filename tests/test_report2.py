"""Bug report 2: the witness must not trust an under-resolved integral (H1),
out-of-bounds indices must not clamp silently (M2), function-valued
recurrences fail cleanly (M1), the recurrence message reads correctly (L1),
and the quadrature order can be raised (Q1)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program, SelError  # noqa: E402

FILM = """
film = @[v: R -> R] int[x: -{h}..{h}] u(x) * sqrt(1 + ('[x] u(x))^2)
  where u(x) = exp(({h}^2 - x^2) * v(x))
film via newton disc v: cheb(12){quad}
"""


def test_gamed_quadrature_is_caught_by_the_requadrature_check():
    # past the critical ring separation no catenoid exists; the infimum is the
    # Goldschmidt value 1, and no admissible surface has J < 1. The solver
    # hides all the area between the last Gauss node and the wall; the witness
    # must not report that as converged.
    w = Program(FILM.format(h=0.7, quad="")).run("film")
    assert w.converged is False
    assert "under-resolved" in w.note
    assert "strict local minimum" not in w.note


def test_raising_quad_approaches_the_goldschmidt_limit_from_above():
    w = Program(FILM.format(h=0.7, quad=" quad 256")).run("film")
    uf = w.fn("u")
    xs = np.linspace(-0.7, 0.7, 200001)
    u = np.asarray(uf(np.asarray(xs)))
    J = np.trapezoid(u * np.sqrt(1 + np.gradient(u, xs) ** 2), xs)
    assert J >= 1.0 - 1e-4
    assert J < 1.05


def test_stable_catenoid_control_is_exact_and_trusted():
    w = Program(FILM.format(h=0.3, quad="")).run("film")
    assert w.converged
    assert "under-resolved" not in w.note
    np.testing.assert_allclose(w.objective, 0.590693, atol=5e-6)


def test_quad_option_sets_the_rule():
    p = Program("""
f = @[v: R -> R] int[x: 0..1] (v(x) - sin(10 pi x))^2
f via newton disc v: cheb(40) quad 256
""")
    w = p.run("f")
    assert w.converged and w.objective < 1e-12


def test_out_of_bounds_index_raises():
    with pytest.raises(SelError, match="out of bounds"):
        Program("t = [1, 2, 3]\nz = t[7]").eval("z")
    with pytest.raises(SelError, match="runs past"):
        Program("t = [1, 2, 3]\nz = t[1..5]").eval("z")


def test_iterated_selection_past_a_schedule_raises():
    with pytest.raises(SelError, match="only 4 entries"):
        Program("""
sched = [1, 2, 3, 4]
c[k] = @[z: [3]] ||z - sched[k]||^2 + 0.001 ||z - c[k-1]||^2
c[0] = [0, 0, 0]
c via newton iterations 4
""").eval("c")


def test_iterated_selection_within_a_schedule_runs():
    p = Program("""
sched = [1, 2, 3, 4]
c[k] = @[z: [3]] ||z - sched[k]||^2 + 0.001 ||z - c[k-1]||^2
c[0] = [0, 0, 0]
c via newton iterations 3
""")
    v = np.asarray(p.eval("c"))
    assert v.shape == (4, 3)
    np.testing.assert_allclose(v[-1], np.full(3, 4), atol=1e-2)   # step 3 tracks sched[3] = 4


def test_function_valued_recurrence_fails_cleanly():
    with pytest.raises(SelError, match="function"):
        Program("""
sched = [1, 2, 3]
zero(x) = 0
u[k] = @[v: R -> R] (int[x: 0..1] ('[x] w(x))^2 / 2 - sched[k] * w(x)
                     + 0.001 * (v(x) - u[k-1](x))^2)
  where w(x) = x * (1 - x) * v(x)
u[0] = zero
u via newton disc v: cheb(6) iterations 2
""").eval("u")


def test_recurrence_message_names_real_lags():
    with pytest.raises(SelError, match=r"u\[k - 1\]"):
        Program("""
sched = [1, 2, 3]
u[k] = @[z: [2]] ||z - sched[k]||^2
u[0] = [0, 0]
u via newton iterations 2
""").eval("u")
