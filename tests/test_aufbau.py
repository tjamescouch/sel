"""The aufbau example: the Coulomb degeneracy, the FD yardsticks, and
the 4s/3d inversion -- every README claim, pinned."""
import importlib.util
import pathlib

import pytest

pytest.importorskip("jax")
pytest.importorskip("scipy")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "aufbau"
_spec = importlib.util.spec_from_file_location("aufbau_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


@pytest.fixture(scope="module")
def _prog():
    p = sel.load(here / "aufbau.sel")
    out = {}
    for name in ["c1s", "c2s", "c3s", "c4s", "c2p", "c3p", "c3d", "c4f",
                 "z1s", "z2s", "z3s", "z4s", "z2p", "z3p", "z3d"]:
        w = p.run(name)
        assert w.converged and w.certified, f"{name}: {w.note}"
        out[name] = float(w.objective)
    return p, out


@pytest.fixture(scope="module")
def E(_prog):
    return _prog[1]


def test_the_coulomb_degeneracy(E):
    for name, n in (("c1s", 1), ("c2s", 2), ("c2p", 2), ("c3s", 3),
                    ("c3p", 3), ("c3d", 3), ("c4s", 4), ("c4f", 4)):
        assert abs(E[name] - reference.coulomb(n)) < (5e-6 if n == 4 else 1e-7)
    assert abs(E["c2s"] - E["c2p"]) < 1e-7
    triple = [E["c3s"], E["c3p"], E["c3d"]]
    assert max(triple) - min(triple) < 1e-7
    assert abs(E["c4s"] - E["c4f"]) < 5e-6


def test_the_screened_levels_match_fd_and_4s_dives_below_3d(E):
    fd_s = reference.fd_levels(0, 4)
    fd_p = reference.fd_levels(1, 2)
    fd_d = reference.fd_levels(2, 1)
    ref = {"z1s": fd_s[0], "z2s": fd_s[1], "z3s": fd_s[2], "z4s": fd_s[3],
           "z2p": fd_p[0], "z3p": fd_p[1], "z3d": fd_d[0]}
    for name, v in ref.items():
        assert abs(E[name] - v) < 2e-4 * max(1.0, abs(v)), (name, E[name], v)
    # penetration orders the split shell, and 4s dives below 3d
    assert E["z3s"] < E["z3p"] < E["z3d"]
    assert E["z4s"] < E["z3d"]
    # while the Coulomb column keeps 4s a shell above 3d
    assert E["c4s"] > E["c3d"]


def test_z3d_via_eigen_agrees_with_the_caveat_still_named(_prog):
    """F101: the README's z3d claim, actually pinned. eigen minimises
    over the directions the norm misses to rounding, so it agrees with
    the iterative route -- but the null-direction caveat still fires
    and the answer stays uncertified."""
    p, E = _prog
    we = p.run("z3d", via="eigen disc x3: cheb(88) quad 150")
    assert any("null norm directions" in c for c in we.caveats)
    assert not we.certified
    assert abs(float(we.objective) - E["z3d"]) < 1e-6
