"""The reforming example: the least-Gibbs-energy composition against the
equilibrium-constant route, which writes the reactions out."""
import pathlib
import sys

import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "reforming"


@pytest.fixture(scope="module")
def run():
    """run.py imports its sibling `reference`, as every example does; load
    both under this example's path and leave sys.modules as it was."""
    saved = {k: sys.modules.pop(k, None) for k in ("run", "reference")}
    sys.path.insert(0, str(here))
    try:
        import run as module
        yield module
    finally:
        sys.path.remove(str(here))
        for k, v in saved.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v


def test_the_composition_matches_the_equilibrium_constants(run):
    p, s = run.solve(Ts=(800.0, 1000.0, 1200.0))
    run.check(p, s)


def test_the_check_sees_a_missing_pressure(run):
    """Drop the pressure from the program and the 20 atm answer must be far
    off: the check would otherwise pass for a wrong free energy."""
    import sel
    src = (here / "reforming.sel").read_text(encoding="utf-8")
    assert src.count("log(P n[i]") == 1
    assert src.count("\nP = 1.0\n") == 1
    src = src.replace("\nP = 1.0\n", "\nP = 20.0\n")

    def off(text):
        p = sel.Program(text)
        ref = run.reference.composition(p.eval("low"), p.eval("high"), 1000.0, 20.0)
        return abs(p.run("eq")["n"] - ref).max()

    assert off(src) < 1e-3              # right with it
    assert off(src.replace("log(P n[i]", "log(n[i]")) > 0.3
