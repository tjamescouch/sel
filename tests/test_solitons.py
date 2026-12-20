"""The solitons example: exact Bogomolny energies and profiles, and the
Skyrmion against a separate scipy boundary-value solve."""
import pathlib
import sys

import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "solitons"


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


def test_energies_and_profiles(run):
    wits = run.solve()
    run.check(wits, run.profiles(wits))


def test_the_vortex_bound_is_special_to_critical_coupling():
    """Doubling the Higgs self-coupling must lift the energy well off pi: the
    check above would otherwise pass for a program that ignores the physics."""
    import sel
    src = (here / "solitons.sel").read_text(encoding="utf-8")
    assert src.count("0.125 r") == 1
    w = sel.Program(src.replace("0.125 r", "0.25 r")).run("vortex")
    assert w.converged
    assert float(w.objective) > 3.3
