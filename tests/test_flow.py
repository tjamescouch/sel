"""The flow example on a 64-point grid: the SEL solve against the FFT solver
in examples/files/flow/reference.py, the energy balance, the viscosity
recovered through the steps, and the order of the time stepping."""
import pathlib
import sys

import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "flow"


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


@pytest.fixture(scope="module")
def small(run):
    """A quarter of the grid and a wider layer, so 21 modes resolve it."""
    import sel
    return sel.load(here / "flow.sel").edit(
        n="n = 64", m="m = 21", d="d = 0.4", T="T = 300", T0="T0 = 100", L="L = 20")


def test_the_flow_matches_the_fft_solver_and_the_viscosity_is_recovered(run, small):
    p, W = run.solve(small)
    run.check(p, W, compare=(100, 300), resolved=None)


def test_halving_the_time_step_cuts_the_error_sixteen_times(run, small):
    e1, e2 = run.time_step(small.edit(dt="dt = 0.04"), steps=50,
                           limits=((1, 1e-3), (2, 1e-4)))
    assert 10 < e1 / e2 < 24


def test_the_check_sees_a_wrong_sign_in_the_advection(run, small):
    """Flip the velocity and the flow must leave the FFT solver's."""
    p = small.edit(adv="adv(w) = Qt ((D (w * S) Qt) * (Q w Dt) - (Q (w * S) Dt) * (D w Qt)) Q")
    with pytest.raises(AssertionError, match="against FFT"):
        run.check(*run.solve(p), compare=(300,), resolved=None)
