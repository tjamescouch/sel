"""The thin-film interference example, on a 96 by 96 picture: the thickness
and the colours against numpy (examples/files/thinfilm/reference.py, sel-free),
and two things known about real films."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "thinfilm"

_spec = importlib.util.spec_from_file_location("thinfilm_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

N = 96


@pytest.fixture(scope="module")
def film():
    p = sel.load(EX / "thinfilm.sel").edit(n=f"n = {N}")
    rgb = np.stack([np.asarray(p.eval(c), float) for c in ("red", "green", "blue")], -1)
    return rgb, np.asarray(p.eval("d"), float)


def test_thickness_and_colours_match_numpy(film):
    rgb, d = film
    d_ref = reference.thickness(N)
    assert np.abs(d - d_ref).max() < 1e-9
    assert np.abs(rgb - reference.colours(d_ref)).max() < 1e-9
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0


def test_a_very_thin_film_is_black_and_a_quarter_wave_film_is_white(film):
    rgb, d = film
    thin = d < 5.0
    assert thin.any() and rgb[thin].max() < 0.2
    quarter = 550.0 / (4 * reference.NF)
    band = np.abs(d - quarter) < 3.0
    assert band.any() and rgb[band].min() > 0.8
    ds = np.linspace(1.0, 200.0, 2000)
    peak = ds[reference.reflectance(ds, np.array([550.0]))[:, 0].argmax()]
    assert abs(peak - quarter) < 0.2


def test_side_by_side_would_have_been_a_matrix_product(film):
    """The `*` in the thickness is needed: without it the two square fields
    are multiplied as matrices, which runs and gives another picture."""
    _, d = film
    p = sel.load(EX / "thinfilm.sel").edit(
        n=f"n = {N}", d="d = dmax max(0.0, u^1.25 (1.0 + swirl) + 0.02 swirl)")
    wrong = np.asarray(p.eval("d"), float)
    assert wrong.shape == d.shape and np.abs(wrong - d).max() > 1.0
