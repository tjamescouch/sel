"""The magnetic pendulum example, on a 64 by 64 picture: the program's
snapshots against the same scheme in numpy, the picture's symmetry, and where
the pendulum ends against an adaptive Runge-Kutta integration
(examples/files/magnet/reference.py, sel-free)."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("scipy")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "magnet"

_spec = importlib.util.spec_from_file_location("magnet_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

N = 64


@pytest.fixture(scope="module")
def snapshots():
    p = sel.load(EX / "magnet.sel").edit(n=f"n = {N}", r=f"r = {N}")
    return np.asarray(p.eval("sx"), float), np.asarray(p.eval("sy"), float)


def test_the_snapshots_are_the_same_scheme_in_numpy(snapshots):
    sx, sy = snapshots
    assert sx.shape == (15, N, N)
    x0, y0 = reference.grid(N, 2.4)
    ex, ey = reference.euler(x0, y0, 1500, 0.03, 100)
    assert np.abs(sx - ex).max() < 1e-6
    assert np.abs(sy - ey).max() < 1e-6


def test_every_point_settles_and_the_picture_mirrors(snapshots):
    sx, sy = snapshots
    home, dist = reference.home(sx[-1], sy[-1])
    assert dist.max() < 0.1
    assert set(np.unique(home)) == {0, 1, 2}
    # top to bottom, with the two left magnets swapped
    assert (home == np.array([0, 2, 1])[home[::-1]]).all()


def test_adaptive_runge_kutta_ends_over_the_same_magnet(snapshots):
    sx, sy = snapshots
    home, _ = reference.home(sx[-1], sy[-1])
    x0, y0 = reference.grid(N, 2.4)
    pts = np.random.default_rng(0).integers(0, N, (40, 2))
    same = 0
    for i, j in pts:
        fx, fy = reference.settle(x0[i, j], y0[i, j], 45.0)
        same += int(reference.home(np.array(fx), np.array(fy))[0] == home[i, j])
    assert same >= 36, same


def test_a_band_is_rows_of_the_whole_picture(snapshots):
    sx, _ = snapshots
    p = sel.load(EX / "magnet.sel").edit(n=f"n = {N}", r="r = 8", i0="i0 = 24")
    band = np.asarray(p.eval("sx"), float)
    assert np.abs(band - sx[:, 24:32]).max() < 1e-9
