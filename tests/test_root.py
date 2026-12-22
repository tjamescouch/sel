"""via root, domains in types, acos and asin."""
import math

import pytest

import sel
from sel.parser import parse
from sel.printer import Printer


def run(src, **kw):
    return sel.Program(src).run("r", **kw)


def test_scalar_root():
    w = run("r = @[x: R] 0 st cos(x) = x\nr via root")
    assert w.converged and abs(float(w["x"]) - 0.7390851332151607) < 1e-12


def test_more_unknowns_than_equations_says_so():
    w = run("r = @[x: [2]] 0 st x[0]^2 + x[1]^2 = 4\nr via root start x: [1.0, 0.5]")
    assert w.converged and "not isolated" in w.note


def test_no_root_is_not_converged():
    w = run("r = @[x: R] 0 st x^2 = 0 - 1\nr via root start x: 0.5")
    assert not w.converged and "not a root" in w.note


def test_more_equations_than_unknowns_reports_the_closest_point():
    w = run("r = @[x: R] 0 st x = 1, x = 2\nr via root")
    assert not w.converged and "closest point" in w.note
    assert abs(float(w["x"]) - 1.5) < 1e-9


@pytest.mark.parametrize("src, why", [
    ("r = @[x: R] x^2 st x = 1", "constant objective"),
    ("r = @[x: R] 0 st x >= 1", "inequality"),
    ("r = @[x: R] 0 st x = 1, x >= 0", "inequality"),
])
def test_refusals(src, why):
    with pytest.raises(sel.SelError, match=why):
        run(src + "\nr via root")


@pytest.mark.parametrize("dom", ["0..L", "0..3"])
def test_boundary_value_problem_on_its_own_domain(dom):
    w = run(f"L = 3.0\nr = @[u: {dom} -> R] 0 st u''(t) + u(t) = 0, u(0) = 0, u(L) = 1\n"
            "r via root disc u: cheb(16)")
    assert w.converged
    assert abs(float(w["u"](1.5)) - math.sin(1.5) / math.sin(3)) < 1e-10


def test_the_type_beats_the_integral():
    w = run("r = @[u: 0..2 -> R] int[t: 0..1] (u(t) - t)^2 st u(2) = 2\nr via newton disc u: cheb(4)")
    assert (w["u"].fn.a, w["u"].fn.b) == (0.0, 2.0)


@pytest.mark.parametrize("dom", ["1..0", "(0..1, R)"])
def test_bad_domains_are_refused(dom):
    args = "x, y" if "(" in dom else "x"
    with pytest.raises(sel.SelError):
        run(f"r = @[u: {dom} -> R] 0 st u({args}) = 1\nr via root disc u: cheb(4, 4)")


@pytest.mark.parametrize("src", ["r = @[u: 0..1 -> R] 0 st u(t) = 1",
                                 "r = @[u: (0..2 pi, -1..1) -> R[2]] 0 st u(x, y)[0] = 1"])
@pytest.mark.parametrize("uni", [False, True])
def test_printer_round_trip(src, uni):
    tree = parse(src)
    assert parse(Printer(uni).program(tree)) == tree


def test_poisson_on_a_rectangle():
    w = run("r = @[u: (0..1, 0..2) -> R] 0 st lap(u)(x, y) = 0 - 1, "
            "u(x, 0) = 0, u(x, 2) = 0, u(0, y) = 0, u(1, y) = 0\nr via root disc u: cheb(16, 16)")
    odd = range(1, 80, 2)
    exact = sum(16 / (math.pi**4 * m * n * (m * m + n * n / 4))
                * math.sin(m * math.pi / 2) * math.sin(n * math.pi / 2) for m in odd for n in odd)
    assert abs(float(w["u"](0.5, 1.0)) - exact) < 1e-5


def test_inverse_trig():
    p = sel.Program("f(x) = '[x] acos(x)")
    assert abs(float(p.eval("acos(0.5)")) - math.pi / 3) < 1e-14
    assert abs(float(p.eval("asin(0.5)")) - math.pi / 6) < 1e-14
    assert abs(float(p.eval("f(0.5)")) + 1 / math.sqrt(0.75)) < 1e-12


def test_a_sweep_and_seeds():
    src = "c = %s\nr = @[x: R] 0 st x^3 - x = c\nr via root seeds 0..4"
    for c in (0.0, 1.0, 2.0):
        x = float(run(src % c)["x"])
        assert abs(x**3 - x - c) < 1e-9


def test_an_outer_selection_differentiates_through_a_root():
    p = sel.Program("s(a) = @[x: R] 0 st x^3 + x = a\n"
                    "fit = @[a: R] (s(a) - 2)^2\nfit via newton start a: 1.0\ns via root")
    w = p.run("fit")
    assert w.converged and abs(float(w["a"]) - 10) < 1e-5


def test_compiling_refuses_root_by_name():
    from sel.compiler import CompileError, compile_source
    with pytest.raises(CompileError, match="via root is not compiled"):
        compile_source("r = @[x: R] 0 st cos(x) = x\nr via root", strict=True)
