"""A strategy option that would change nothing is refused by name, whether
the program is run or compiled."""
import importlib

import pytest

pytest.importorskip("jax")

from sel import Program  # noqa: E402
from sel.compiler import compile_source  # noqa: E402
from sel.values import SelError  # noqa: E402

POINT = "a = @[z: R] (z - 3)^2\na via "
CURVE = "a = @[u: R -> R] int[x: 0.0..1.0] (u(x) - x)^2\na via "
GAME = "a = @[z: [2]] ^[y: [2]] ||z - 1||^2 - ||y - z||^2\na via "
STEPS = "a[k: 0..5] = @[z: R] (z - a[k-1])^2 + (z - 1)^2\na[0] = 0.0\na via "

REFUSED = [
    (POINT, "newton inner z: closed", "the option 'inner z' is not supported"),
    (POINT, "newton inner q: closed", "the option 'inner q' is not supported"),
    (POINT, "grid(linspace(0, 5, 11)) inner q: closed", "the option 'inner q' is not supported"),
    (CURVE, "newton disc u: mlp(8)", "discretisation 'mlp' is not supported yet; use cheb"),
    (CURVE, "adam disc u: mlp(2, 64)", "discretisation 'mlp' is not supported yet; use cheb"),
    (CURVE, "newton disc q: cheb(8)", "no function 'q' to discretise; its functions are: u"),
    (CURVE, "newton disc q: mlp(8)", "no function 'q' to discretise; its functions are: u"),
    (POINT, "newton disc z: cheb(8)", "no function 'z' to discretise; its functions are: none"),
    (GAME, "gda disc q: cheb(8)", "no function 'q' to discretise; its functions are: none"),
    (STEPS, "adam(0.1, 5) disc q: cheb(8)", "no function 'q' to discretise"),
    (STEPS, "adam(0.1, 5) inner q: closed", "the option 'inner q' is not supported"),
]


def solve(source):
    p = Program(source)
    return p.eval("a[5]") if source.startswith("a[") else p.run("a")


@pytest.mark.parametrize("program, via, message", REFUSED)
def test_run_refuses(program, via, message):
    with pytest.raises(SelError, match=message):
        solve(program + via)


@pytest.mark.parametrize("program, via, message", REFUSED)
def test_compile_refuses(program, via, message):
    with pytest.raises(Exception, match=message):
        compile_source(program + via, strict=True)


@pytest.mark.parametrize("program, via", [
    (POINT, "newton start z: 1.0"), (CURVE, "newton disc u: cheb(8)"), (GAME, "gda"),
    (STEPS, "adam(0.1, 5)")])
def test_the_same_programs_run_without_the_option(program, via):
    solve(program + via)
    compile_source(program + via, strict=True)


NESTED = """b(t) = @[u: R -> R] int[x: 0.0..1.0] (u(x) - t x)^2
b via newton disc {}: cheb(6)
a = @[t: R] int[x: 0.0..1.0] (b(t)(x) - 2 x)^2
a via newton"""


def test_a_nested_selection_keeps_its_own_basis(monkeypatch):
    solve_module = importlib.import_module("sel.solvers.solve")
    setup, sizes = solve_module.setup, set()

    def spy(ev, sel, plan, label):
        pb = setup(ev, sel, plan, label)
        if label == "b":
            sizes.add(int(pb.x0.size))
        return pb

    monkeypatch.setattr(solve_module, "setup", spy)
    assert abs(float(Program(NESTED.format("u")).run("a").value) - 2) < 1e-6
    assert sizes == {6}


def test_a_nested_selection_refuses_a_basis_for_nothing():
    with pytest.raises(SelError, match="'b' has no function 'q' to discretise"):
        Program(NESTED.format("q")).run("a")
