"""The hydrogen example: every README claim, pinned.  The solves produce
pure numbers; reference.py converts them with CODATA inputs and the test
holds the results against the measured values."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "hydrogen"
_spec = importlib.util.spec_from_file_location("hydrogen_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


@pytest.fixture(scope="module")
def wits():
    p = sel.load(here / "hydrogen.sel")
    out = {}
    for name in ("h1s", "h2s", "stark"):
        w = p.run(name)
        assert w.converged and w.violation < 1e-8, f"{name}: {w.note}"
        out[name] = w
    return out


def test_the_solved_energies_are_the_closed_forms(wits):
    assert abs(float(wits["h1s"].objective) - reference.E_1S) < 1e-8
    assert abs(float(wits["h2s"].objective) - reference.E_2S) < 1e-7
    assert abs(float(wits["stark"].objective) - reference.E_STARK2) < 1e-6


def test_the_laboratory_numbers_come_out(wits):
    e1 = float(wits["h1s"].objective)
    e2 = float(wits["h2s"].objective)
    es = float(wits["stark"].objective)

    ion = reference.ionization_ev(e1)
    assert abs(ion - reference.ION_EV_MEASURED) < 3e-4

    lym = reference.lyman_alpha_nm(e1, e2)
    assert abs(lym - reference.LYMAN_NM_MEASURED) < 5e-3

    # density at the proton: R(0) = (4 / Rm) w1(0), pi psi(0)^2 = R(0)^2 / 4
    w1 = wits["h1s"]["w1"]
    r0 = (4.0 / 30.0) * abs(float(np.asarray(w1(0.0))))
    pi_psi0_sq = r0 * r0 / 4.0
    assert abs(pi_psi0_sq - reference.PI_PSI0_SQ) < 1e-7

    hf = reference.hyperfine_mhz(pi_psi0_sq, anomalous=True)
    hf2 = reference.hyperfine_mhz(pi_psi0_sq, anomalous=False)
    assert abs(hf - reference.HF_MHZ_MEASURED) < 0.5
    # the 21 cm line sees the electron's anomalous moment: g_e = 2 is worse
    assert abs(hf - reference.HF_MHZ_MEASURED) < abs(hf2 - reference.HF_MHZ_MEASURED)

    alpha = -2.0 * es
    assert abs(alpha - reference.ALPHA_POL) < 2e-5
