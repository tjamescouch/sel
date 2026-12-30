"""The conformance suite, compiled: `sel compile --strict` either refuses a
case by naming the construct it does not compile, or gives what suite.json
says. The adversarial programs too: compiled, they claim no more than sel does.
"""
import json
import pathlib

import numpy as np
import pytest

from sel import SelError
from sel.compiler import CompileError, compile_source
from sel.lexer import LexError
from sel.parser import ParseError

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUITE = json.loads((ROOT / "conformance" / "suite.json").read_text(encoding="utf-8"))["cases"]
TRAPS = json.loads((ROOT / "adversarial" / "suite.json").read_text(encoding="utf-8"))["cases"]

# What the compiler does not compile yet, and the words it refuses with. A case
# that starts to compile must be taken off this list.
ROOT_, EIGEN = "via root is not compiled yet", "via eigen (a generalized eigensolve) is not compiled yet"
REFUSED = {
    **dict.fromkeys(["function/boundary-value-problem-by-root", "function/derivative-condition",
                     "function/poisson-on-a-rectangle", "root/closest-point",
                     "root/cubic-with-a-constant", "root/no-root", "root/not-isolated",
                     "root/outer-selection-through-a-root", "root/scalar", "root/system",
                     "root-far-start", "root-no-solution-near", "triple-root"], ROOT_),
    "function/harmonic-oscillator": EIGEN,
    "select/eigen": EIGEN,
    "select/grid": "via grid is not compiled yet",
    "select/nelder": "via nelder is not compiled yet",
    "select/saddle": "games compile via gda(lr, steps)",
    "values/attention": "cannot tell the range of index 'j'",
    "values/coupled-recurrences": "coupled recurrences at the top level are not compiled yet",
}


def build(source):
    scope = {"__name__": "compiled"}
    exec(compile(compile_source(source, strict=True), "compiled", "exec"), scope)
    return scope["program"]()


class Run:
    """A compiled program asked the questions a case asks."""

    def __init__(self, source):
        self.program, self.solved = build(source), {}

    def solve(self, name):
        if name not in self.solved:
            self.solved[name] = getattr(self.program, name + "_solve")()
        return self.solved[name][1]

    def value(self, name):
        v = getattr(self.program, name)
        v = v() if callable(v) else v
        return np.asarray(next(iter(v.values())) if isinstance(v, dict) and len(v) == 1 else v,
                          dtype=float)


def check(run, c):
    """What is wrong with the compiled program's answer, or None."""
    kind, name = c["kind"], c["name"]
    if kind == "converged":
        info = run.solve(name)
        if bool(info["converged"]) != c["value"]:
            return f"{name}: converged is {info['converged']}, not {c['value']}: {info.get('note')}"
        return None
    got = np.asarray(run.solve(name)["objective"] if kind == "objective" else run.value(name), float)
    want = np.asarray(c["value"], dtype=float).reshape(c["shape"])
    if got.shape != want.shape:
        return f"{name}: shape {got.shape}, not {want.shape}"
    off = float(np.max(np.abs(got - want), initial=0.0))
    return None if off <= c["atol"] else f"{name}: off by {off:.3g}, more than {c['atol']:g}"


@pytest.mark.parametrize("case", SUITE, ids=lambda c: c["id"])
def test_case(case):
    checks, source = case["checks"], case["source"]
    if case["id"] in REFUSED:
        with pytest.raises(CompileError) as e:
            build(source)
        assert REFUSED[case["id"]] in str(e.value)
        return
    if checks[0]["kind"] == "syntax_error":
        with pytest.raises((ParseError, LexError)):
            build(source)
        return
    refused = [c["name"] for c in checks if c["kind"] == "refused"]
    if refused:
        # on purpose: refused by the compiler, or by the program when it runs;
        # anything else (a RecursionError, a bare TypeError) is a crash
        try:
            run = Run(source)
        except (CompileError, SelError):
            assert len(refused) == len(checks)
            return
        for name in refused:
            with pytest.raises((IndexError, ValueError)):
                run.solve(name) if hasattr(run.program, name + "_solve") else run.value(name)
    else:
        run = Run(source)
    wrong = [w for c in checks if c["kind"] != "refused" for w in [check(run, c)] if w]
    assert not wrong, "\n".join(wrong)


def test_the_refused_list_names_cases_that_exist():
    assert set(REFUSED) <= {c["id"] for c in SUITE + TRAPS}


@pytest.mark.parametrize("case", TRAPS, ids=lambda c: c["id"])
def test_a_trap(case):
    """An answer sel refuses to give may come back from a compiled solve, which
    has only `converged` to say so with. It must."""
    if case["id"] in REFUSED:
        with pytest.raises(CompileError) as e:
            build(case["source"])
        assert REFUSED[case["id"]] in str(e.value)
        return
    run = Run(case["source"])
    wrong = []
    for c in case["checks"]:
        if c["kind"] == "refused":
            if run.solve(c["name"])["converged"]:
                wrong.append(f"{c['name']}: sel refuses this, and compiled it says converged")
        elif w := check(run, c):
            wrong.append(w)
    assert not wrong, "\n".join(wrong)
