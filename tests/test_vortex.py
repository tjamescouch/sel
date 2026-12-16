"""The Burgers-Rott vortex family's checks, compact: each solved circulation
profile against the exact 3D Navier-Stokes closed form, and the vortex-
stretching spin-up (lower viscosity -> faster, tighter core)."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "vortex"
_spec = importlib.util.spec_from_file_location("vortex_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402

TOLS = {"viscous": 1e-8, "balanced": 1e-6, "stretched": 2e-4}


@pytest.fixture(scope="module")
def solved():
    prog = sel.Program((here / "vortex.sel").read_text(),
                       data=dict(gam=reference.GAM, nu_low=0.25, nu_mid=0.06, nu_high=0.02))
    ws = {name: prog.run(name) for name, _, _ in reference.REGIMES}
    assert all(w.converged for w in ws.values())
    return ws


def test_circulation_matches_the_exact_navier_stokes_solution(solved):
    rs = np.linspace(0.02, 1.0, 200)
    for name, nu, _ in reference.REGIMES:
        v = solved[name]["v"]
        g_sel = rs**2 + rs * (1.0 - rs) * np.array([float(v(float(r))) for r in rs])
        g_ref = reference.burgers_rott_g(rs, reference.GAM, nu)
        assert float(np.max(np.abs(g_sel - g_ref))) < TOLS[name], name


def test_vortex_stretching_spins_up_the_core(solved):
    rs = np.linspace(0.02, 1.0, 200)
    peaks = []
    for name, _, _ in reference.REGIMES:
        v = solved[name]["v"]
        g = rs**2 + rs * (1.0 - rs) * np.array([float(v(float(r))) for r in rs])
        peaks.append(float(np.max(g / rs)))
    assert peaks[0] < peaks[1] < peaks[2]
