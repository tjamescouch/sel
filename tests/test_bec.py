"""examples/files/bec: the rotating Gross-Pitaevskii vortex lattice, tested at
full scale (minutes, so marked slow): the constraint and energy re-measured
by trapezoid rule, and the quantised +1 winding of every seeded core."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.slow

pytest.importorskip("jax")
pytest.importorskip("matplotlib")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "bec"
# run.py does a plain `import reference`. Let it find its neighbour, then take
# both the path and the name back, so no later test file imports this one's.
_before = sys.modules.pop("reference", None)
sys.path.insert(0, str(here))
try:
    _spec = importlib.util.spec_from_file_location("bec_run", here / "run.py")
    run = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(run)
    reference = run.reference
finally:
    sys.path.remove(str(here))
    sys.modules.pop("reference", None)
    if _before is not None:
        sys.modules["reference"] = _before


@pytest.fixture(scope="module")
def solved():
    # the seed lives in bec.sel now; solve() takes no arguments (F79)
    return run.solve()


def test_constraint_and_energy_hold_independently(solved):
    xs, X, Y = reference.grid()
    U = np.asarray(solved["u"](X, Y))
    V = np.asarray(solved["v"](X, Y))
    assert abs(reference.norm_l2(U, V, xs) - 1.0) < 1e-4
    e = reference.gp_energy(U, V, xs, run.G, run.OMEGA)
    assert abs(e - float(solved.objective)) < 2e-2


def test_vortices_are_a_lattice_of_unit_windings(solved):
    xs, X, Y = reference.grid()
    U = np.asarray(solved["u"](X, Y))
    V = np.asarray(solved["v"](X, Y))
    cores = reference.find_cores(U, V, xs)
    assert len(cores) == 8                  # one central core, seven in a ring
    r = sorted(np.hypot(cx, cy) for cx, cy, _ in cores)
    assert r[0] < 0.8 and all(1.4 < q < 3.6 for q in r[1:])
    for cx, cy, _ in cores:
        assert abs(reference.winding(solved["u"], solved["v"], cx, cy) - 1.0) < 1e-3


def test_the_box_holds_the_cloud(solved):
    # the regression this example shipped once: a [-3.5, 3.5] box
    # truncated the cloud and squeezed the lattice square
    xs, X, Y = reference.grid()
    U = np.asarray(solved["u"](X, Y))
    V = np.asarray(solved["v"](X, Y))
    assert reference.boundary_ratio(U, V) < 1e-3
