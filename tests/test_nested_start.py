"""A nested selection starts where its own via line says (F199, F200)."""
import pytest

pytest.importorskip("jax")

from sel import Program  # noqa: E402
from sel.compiler import compile_source  # noqa: E402

# two basins: from z = 1 the value is 1 - 0.0125 t, from z = 0 it is near -1
TWO = """b(t) = @[z: R] (z^2 - 1)^2 + 0.1 t z
b via {}
a = @[t: R] (b(t) - 1)^2 + (t - 1)^2
a via {}
"""
PLAIN = "b(t) = @[z: R] (z - t)^2\nb via {}\na = @[t: R] (b(t) - 2)^2\na via newton\n"


def compiled(source):
    ns = {"__name__": "compiled"}
    exec(compile_source(source, strict=True), ns)
    params, info = ns["program"]().a_solve()
    return float(params["t"]), info["objective"]


@pytest.mark.parametrize("start", ["start z: 1.0", "start 1.0"])
@pytest.mark.parametrize("outer", ["grid(linspace(0, 2, 21))", "newton", "nelder"])
def test_the_start_is_used(outer, start):
    w = Program(TWO.format("newton " + start, outer)).run("a")
    assert float(w["t"]) == pytest.approx(1.0, abs=1e-3) and w.objective < 1e-3


@pytest.mark.parametrize("start", ["start z: 1.0", "start 1.0", "start z: s0"])
def test_the_compiled_program_uses_it_too(start):
    t, objective = compiled("s0 = 1.0\n" + TWO.format("newton " + start, "newton"))
    assert t == pytest.approx(1.0, abs=1e-3) and objective < 1e-3


def test_it_holds_with_a_constraint():
    source = ("b(t) = @[z: [2]] z[0] + 0.1 t z[1] st ||z||^2 = 1\n"
              "b via newton start z: [-0.8, -0.6]\n"
              "a = @[t: R] (b(t)[0] + 1)^2 + (t - 1)^2\na via newton\n")
    w = Program(source).run("a")
    assert compiled(source)[0] == pytest.approx(float(w["t"]), abs=1e-6)


@pytest.mark.parametrize("via, message", [
    ("newton inner q: closed", "the option 'inner q' is not supported"),
    ("newton disc q: cheb(5)", "no function 'q' to discretise"),
    ("newton start q: 1.0", "no variable 'q' to start from")])
def test_its_wrong_options_are_refused(via, message):
    source = PLAIN.format(via)
    with pytest.raises(Exception, match=message):
        Program(source).run("a")
    with pytest.raises(Exception, match=message):
        compile_source(source, strict=True)


@pytest.mark.parametrize("via", ["nelder", "grid(linspace(0, 2, 21))"])
def test_compiling_a_gradient_free_solver_is_refused(via):
    """It compiled, and the solve then stopped with KeyError: 'nelder'."""
    with pytest.raises(Exception, match="is not compiled yet"):
        compile_source(f"a = @[t: R] (t - 1)^2\na via {via}\n", strict=True)
